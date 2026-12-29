# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming S3 codes to 24 kHz speech using the MiniCPM-o 5.5 causal or original HiFT weights.

Accelerates CUDA serving with:
1. MiniCPM-o 4.5's ``BatchedToken2Wav`` Flow engine (Whole-Euler CFM CUDA Graphs,
   fused DiT body, Flow encoder graphs, cached prompt/setup states).
2. Accelerated ``CausalHiFTGenerator`` + ``BoundedVocoder`` (``block_frames=64``,
   weight-norm removal, GPU-native ``F.pad`` in ``CausalConv1d``, GPU-resident
   ``stft_window``, host-sync-free ``overlap_add_istft``, FP32 ``f0_predictor``
   with FP64 phase accumulation, CUDA-graphed ``decode``, and steady-state
   multi-session vocoder batching).
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from contextlib import ExitStack, nullcontext
from copy import copy
from dataclasses import dataclass, replace
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.model_executor.models.common.istft import overlap_add_istft, retain_istft_tensors
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.flow_encoder_graph import _precision_state
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs import ResidentAttCache
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import (
    BatchedToken2Wav,
    BatchedToken2WavState,
    _pad_hidden_rows,
    _trim_streaming_cache,
    state_shape_signature,
)
from vllm_omni.model_executor.models.minicpmo_4_5.config import read_bool_flag
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import (
    MiniCPMO45Code2Wav,
    _read_reference_wav,
    _RequestState,
    _resolve_model_dir,
    _stage_matmul_policy,
    _WorkItem,
)
from vllm_omni.model_executor.models.minicpmo_5_5.causal_hift_conv import patch_causal_hift_convs
from vllm_omni.model_executor.models.minicpmo_5_5.causal_hift_snake import patch_causal_hift_snakes
from vllm_omni.platforms.interface import pause_gc_during_capture
from vllm_omni.utils.cuda_stream import create_cuda_stream
from vllm_omni.utils.device_copy import DeviceStager, PinnedHostBuffer, index_to_device

logger = init_logger(__name__)

SAMPLE_RATE = 24000
SILENCE_CODE = 4218
CODES_PER_SECOND = 25
FIRST_FLUSH_MIN = 10
SILENCE_PREFIX_TOKENS = 3
DEFAULT_CAUSAL_HIFT_BLOCK_FRAMES = 64
_MAX_AUX_GRAPH_BATCH = 32
_SHORT_COMPACT_QUERY_FRAMES = 12
_COMPACT_QUERY_FRAMES = 24
_MID_COMPACT_QUERY_FRAMES = 36
_COMPACT_QUERY_BUCKETS = (_SHORT_COMPACT_QUERY_FRAMES, _COMPACT_QUERY_FRAMES, _MID_COMPACT_QUERY_FRAMES)
_OVERFLOW_FLOW_HISTORY = 1024
_TERMINAL_SINGLE_PASS_EXTRA_TOKENS = 1


def _terminal_single_pass_tokens(lookahead: int, block_frames: int) -> int:
    """Return the largest final token count eligible for single-pass terminal decode.

    ``CausalHiFT`` receives two mel frames per codec token. The normal codec
    block plus one extra token is eligible when it fits ``block_frames``; smaller
    ``block_frames`` never shrink the steady block width below ``block``.
    """
    block = CODES_PER_SECOND + int(lookahead)
    limit = block + _TERMINAL_SINGLE_PASS_EXTRA_TOKENS
    return limit if int(block_frames) >= limit * 2 else block


def _terminal_overflow_query_cap(query_frames: int) -> int:
    """Return the split-KV query bucket used for a terminal mel width."""
    frames = int(query_frames)
    if frames <= 58:
        return 58
    return ((frames + 15) // 16) * 16


@dataclass(frozen=True)
class _TurnState(BatchedToken2WavState):
    pending: tuple[int, ...] = ()
    pending_text: torch.Tensor | None = None
    flushed: bool = False
    mel_floor: int = 0
    started: bool = True
    partial_frames: int = 0
    early_first_pending: bool = False


def _hift_batches(max_batch: int, *, dense: bool) -> tuple[int, ...]:
    """Include the configured cap alongside dense steady sizes or sparse padding buckets."""
    cap = min(max_batch, _MAX_AUX_GRAPH_BATCH)
    if cap < 2:
        return ()
    sizes = range(2, 17) if dense or cap < 4 else (4, 8, 16, 24)
    return tuple(b for b in sizes if b < cap) + (cap,)


def _cuda_precision_amp_key() -> tuple[Any, ...]:
    """Capture-time TF32/matmul precision + CUDA autocast state for graph keys."""
    return (
        _precision_state(),
        bool(torch.is_autocast_enabled("cuda")),
        torch.get_autocast_dtype("cuda"),
    )


class _F0PredictorGraphWrapper:
    """Bounded CUDA-Graph wrapper for FP32 ``CausalConvRNNF0Predictor``.

    Reuses a single shared CUDA graph memory pool per device and supports
    padded batch replay (each batch row is independent Conv1d + ELU) under
    strict IEEE-754 FP32 (B=1 exact 0-ULP; padded batch <=1-2 ULP).
    """

    def __init__(self, f0_fn, *, max_graphs: int = 256, capture_after: int = 16):
        self._f0_fn = f0_fn
        self._max_graphs = max(1, int(max_graphs))
        self._capture_after = max(1, int(capture_after))
        self._precapturing = False
        self._graphs: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._seen: OrderedDict[tuple[Any, ...], int] = OrderedDict()
        self._pools: dict[int, Any] = {}
        self._streams: dict[int, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}
        self._disabled = False

    def _disable(self) -> None:
        self._disabled = True
        for primary, side in self._streams.values():
            primary.synchronize()
            side.synchronize()
        for entry in self._graphs.values():
            graph = entry[0]
            if hasattr(graph, "reset"):
                graph.reset()
        self._graphs.clear()
        self._pools.clear()
        self._streams.clear()
        self._seen.clear()

    def __call__(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if len(args) == 1 and not kwargs:
            finalize = bool(args[0])
        elif not args and (not kwargs or set(kwargs) == {"finalize"}):
            finalize = bool(kwargs.get("finalize", False))
        else:
            return self._f0_fn(x, *args, **kwargs)
        if self._disabled or not x.is_cuda or torch.is_grad_enabled() or x.ndim != 3:
            return self._f0_fn(x, finalize=finalize)

        with torch.accelerator.device_index(x.device.index) if torch.cuda.is_initialized() else nullcontext():
            current = torch.cuda.current_stream(x.device)
            streams = self._streams.get(x.device.index)
            if torch.cuda.is_current_stream_capturing() or (streams is not None and current != streams[0]):
                return self._f0_fn(x, finalize=finalize)
            return self._run(x, finalize, current)

    def _run(self, x: torch.Tensor, finalize: bool, current: torch.cuda.Stream) -> torch.Tensor:
        prec = _cuda_precision_amp_key()
        key = (tuple(x.shape), x.dtype, bool(finalize), x.device.index, prec)
        entry = self._graphs.get(key)
        if entry is not None:
            graph, static_x, static_out = entry
            static_x.copy_(x)
            graph.replay()
            return static_out.clone()

        batch = int(x.shape[0])
        if not self._precapturing and batch > 1:
            for cand_b in range(batch + 1, _MAX_AUX_GRAPH_BATCH + 1):
                candidate = ((cand_b, *key[0][1:]), key[1], key[2], key[3], prec)
                entry = self._graphs.get(candidate)
                if entry is None:
                    continue
                graph, static_x, static_out = entry
                static_x[:batch].copy_(x)
                static_x[batch:].zero_()
                graph.replay()
                return static_out[:batch].clone()

        if len(self._graphs) >= self._max_graphs:
            return self._f0_fn(x if x.is_contiguous() else x.contiguous(), finalize=finalize)

        if not self._precapturing and self._capture_after > 1:
            count = self._seen.get(key, 0) + 1
            self._seen[key] = count
            self._seen.move_to_end(key)
            if len(self._seen) > 512:
                self._seen.popitem(last=False)
            if count < self._capture_after:
                return self._f0_fn(x if x.is_contiguous() else x.contiguous(), finalize=finalize)

        try:
            return self._capture(key, x, finalize, current)
        except torch.OutOfMemoryError:
            self._disable()
            if self._precapturing:
                raise
            logger.warning("Insufficient memory for CausalHiFT f0_predictor graph capture, using eager f0")
        return self._f0_fn(x if x.is_contiguous() else x.contiguous(), finalize=finalize)

    def _capture(
        self,
        key: tuple[Any, ...],
        x: torch.Tensor,
        finalize: bool,
        current: torch.cuda.Stream,
    ) -> torch.Tensor:
        dev = x.device.index
        if dev not in self._streams:
            pool = torch.cuda.graph_pool_handle()
            self._streams[dev] = (current, torch.cuda.Stream(device=x.device))
            self._pools[dev] = pool
        _, side_stream = self._streams[dev]
        x_c = x if x.is_contiguous() else x.contiguous()
        self._f0_fn(x_c, finalize=finalize)
        side_stream.wait_stream(current)
        try:
            with torch.cuda.stream(side_stream):
                for _ in range(2):
                    self._f0_fn(x_c, finalize=finalize)
        finally:
            current.wait_stream(side_stream)

        with torch.inference_mode(False), torch.no_grad():
            static_x = x_c.detach().clone()
        graph = torch.cuda.CUDAGraph()
        with pause_gc_during_capture(), torch.cuda.graph(graph, pool=self._pools[dev], stream=side_stream):
            static_out = self._f0_fn(static_x, finalize=finalize)
        graph.replay()
        self._graphs[key] = (graph, static_x, static_out)
        self._seen.pop(key, None)
        return static_out.clone()

    def precapture_batches(self, device: torch.device, max_batch: int) -> None:
        """Expand observed B=1 shapes across steady/terminal batch buckets in the shared pool."""
        if self._disabled or max_batch < 2 or len(self._graphs) >= self._max_graphs:
            return
        dense_batches = _hift_batches(max_batch, dense=True)
        # Prioritize terminal (finalize=True) keys across dense batches so B=3..15
        # finalization hits exact graphs without padding waste or budget starvation.
        for key in sorted(list(self._graphs), key=lambda k: not k[2]):
            x_shape, x_dtype, is_final, dev = key[:4]
            tail = key[4:]
            if dev != device.index or len(x_shape) != 3 or x_shape[0] != 1:
                continue
            for batch in dense_batches:
                if len(self._graphs) >= self._max_graphs:
                    return
                cand_shape = (batch, x_shape[1], x_shape[2])
                if (cand_shape, x_dtype, is_final, dev, *tail) in self._graphs:
                    continue
                self(torch.zeros(cand_shape, device=device, dtype=x_dtype), finalize=is_final)


_HARMONIC_TRITON_KERNELS: Any = None  # None=uninitialized, False=unavailable, tuple=ready


def _get_harmonic_triton_kernels() -> tuple[Any, Any] | None:
    """Lazily compile the 2-kernel Triton batched harmonic source kernels on CUDA."""
    global _HARMONIC_TRITON_KERNELS
    if _HARMONIC_TRITON_KERNELS is not None:
        return None if _HARMONIC_TRITON_KERNELS is False else _HARMONIC_TRITON_KERNELS
    if torch.version.hip is not None:
        _HARMONIC_TRITON_KERNELS = False
        return None
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice
    except Exception:
        _HARMONIC_TRITON_KERNELS = False
        return None

    @triton.jit(do_not_specialize=("t_dim",))
    def _harmonic_phase_kernel(
        f0_ptr,
        phase_ptr,
        cycles_ptr,
        sine_ptr,
        namp_ptr,
        t_dim,
        sr,
        hop_f64,
        voiced_thresh,
        sine_amp,
        noise_std,
        unvoiced_amp,
        h_dim: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        h_offs = tl.arange(0, 16)
        hm = h_offs < h_dim
        harm = (h_offs + 1).to(tl.float32)
        acc = tl.zeros((16,), dtype=tl.float64)
        ph0 = tl.load(phase_ptr + pid_b * h_dim + h_offs, mask=hm, other=0.0)
        two_pi = 6.283185307179586
        for t in range(t_dim):
            bt = pid_b * t_dim + t
            f0_val = tl.load(f0_ptr + bt)
            x = (f0_val * harm) / sr
            inc_f32 = x - tl.floor(x)
            inc_f32 = tl.where(inc_f32 >= 1.0, 0.0, inc_f32)
            acc = acc + inc_f32.to(tl.float64)
            cyc = acc * hop_f64 + ph0
            tl.store(cycles_ptr + bt * h_dim + h_offs, cyc, mask=hm)
            frac = cyc - tl.floor(cyc)
            frac = tl.where(frac >= 1.0, 0.0, frac)
            s_val = libdevice.sin(frac * two_pi).to(tl.float32)
            voiced = tl.where(f0_val > voiced_thresh, 1.0, 0.0).to(tl.float32)
            sv = (s_val * sine_amp) * voiced
            tl.store(sine_ptr + bt * h_dim + h_offs, sv, mask=hm)
            namp = voiced * noise_std + (1.0 - voiced) * unvoiced_amp
            tl.store(namp_ptr + bt, namp)

    @triton.jit(do_not_specialize=("t_dim", "table_len"))
    def _fused_harmonic_excitation_kernel(
        sine_ptr,
        namp_ptr,
        table_ptr,
        offsets_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        t_dim,
        table_len,
        hop: tl.constexpr,
        h_dim: tl.constexpr,
        block_s: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_t = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)
        s_offs = pid_s * block_s + tl.arange(0, block_s)
        sm = s_offs < hop
        sample_idx = pid_t * hop + s_offs.to(tl.int64)
        start = tl.load(offsets_ptr + pid_b).to(tl.int64)
        t_pos = (start + sample_idx) % table_len
        bt = pid_b * t_dim + pid_t
        namp = tl.load(namp_ptr + bt)
        bias = tl.load(b_ptr)
        acc = tl.full((block_s,), bias, dtype=tl.float32)
        sine_base = bt * h_dim
        for h in tl.static_range(h_dim):
            sv = tl.load(sine_ptr + sine_base + h)
            tv = tl.load(table_ptr + t_pos * h_dim + h, mask=sm, other=0.0)
            wv = tl.load(w_ptr + h)
            ex = sv + namp * tv
            acc += ex * wv
        y = libdevice.tanh(acc)
        tl.store(out_ptr + bt * hop + s_offs.to(tl.int64), y, mask=sm)

    _HARMONIC_TRITON_KERNELS = (_harmonic_phase_kernel, _fused_harmonic_excitation_kernel)
    return _HARMONIC_TRITON_KERNELS


class _CausalHiFTDecodeGraphWrapper:
    """Bounded CUDA-Graph wrapper for ``CausalHiFTGenerator.decode``.

    Uses a single shared CUDA graph memory pool per device so distinct
    shapes reuse intermediate workspace VRAM instead of allocating a private
    pool per captured graph.
    """

    def __init__(self, decode_fn, *, max_graphs: int = 256, capture_after: int = 1):
        self._decode_fn = decode_fn
        self._max_graphs = max(1, int(max_graphs))
        self._capture_after = max(1, int(capture_after))
        self._precapturing = False
        self._graphs: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._seen: OrderedDict[tuple[Any, ...], int] = OrderedDict()
        self._pools: dict[int, Any] = {}
        self._streams: dict[int, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}
        self._extra_lanes: list[_CausalHiFTDecodeGraphWrapper] = []
        self._lane_streams: dict[int, list[torch.cuda.Stream]] = {}
        self._terminal_active = False
        self._disabled = False

    def _clear_terminal_lanes(self) -> None:
        """Drain replays before releasing graph pools and their capture-stream allocations."""
        for streams in self._lane_streams.values():
            for stream in streams:
                stream.synchronize()
        self._lane_streams.clear()
        for lane in self._extra_lanes:
            lane._disable()
        self._extra_lanes.clear()

    def _disable(self) -> None:
        # A shared pool and all graphs referring to it retire together.
        self._disabled = True
        self._clear_terminal_lanes()
        for primary, side in self._streams.values():
            primary.synchronize()
            side.synchronize()
        for entry in self._graphs.values():
            graph = entry[0]
            if hasattr(graph, "reset"):
                graph.reset()
        self._graphs.clear()
        self._pools.clear()
        self._streams.clear()
        self._seen.clear()

    def __call__(self, x: torch.Tensor, s: torch.Tensor | None = None, finalize: bool = False) -> torch.Tensor:
        return self.decode_sliced(x, s, finalize=finalize, emit_start=0)

    def decode_sliced(
        self,
        x: torch.Tensor,
        s: torch.Tensor | None = None,
        *,
        finalize: bool = False,
        emit_start: int = 0,
    ) -> torch.Tensor:
        if s is None:
            s = x.new_zeros((x.shape[0], 1, 0))
        if self._disabled or self._terminal_active or not x.is_cuda or torch.is_grad_enabled() or x.device != s.device:
            out = self._decode_fn(
                x if x.is_contiguous() else x.contiguous(),
                s if s.is_contiguous() else s.contiguous(),
                finalize=finalize,
            )
            return out[:, emit_start:] if emit_start > 0 else out

        with torch.accelerator.device_index(x.device.index) if torch.cuda.is_initialized() else nullcontext():
            current = torch.cuda.current_stream(x.device)
            streams = self._streams.get(x.device.index)
            # Shared workspace and the static buffers require serialized replay
            # through the same stream, including the output clone.
            if torch.cuda.is_current_stream_capturing() or (streams is not None and current != streams[0]):
                out = self._decode_fn(
                    x if x.is_contiguous() else x.contiguous(),
                    s if s.is_contiguous() else s.contiguous(),
                    finalize=finalize,
                )
                return out[:, emit_start:] if emit_start > 0 else out
            return self._run(x, s, finalize, current, emit_start=emit_start)

    def _run(
        self,
        x: torch.Tensor,
        s: torch.Tensor,
        finalize: bool,
        current: torch.cuda.Stream,
        *,
        emit_start: int = 0,
    ) -> torch.Tensor:
        prec = _cuda_precision_amp_key()
        key = (tuple(x.shape), tuple(s.shape), x.dtype, s.dtype, bool(finalize), x.device.index, prec)
        entry = self._graphs.get(key)
        if entry is not None:
            graph, static_x, static_s, static_out, _retained = entry
            static_x.copy_(x)
            static_s.copy_(s)
            graph.replay()
            return (static_out[:, emit_start:] if emit_start > 0 else static_out).clone()

        # Only the batch dimension may differ. Each HiFT row is independent.
        batch = int(x.shape[0])
        if not self._precapturing and batch > 1 and int(s.shape[0]) == batch:
            for cand_b in range(batch + 1, _MAX_AUX_GRAPH_BATCH + 1):
                candidate = ((cand_b, *key[0][1:]), (cand_b, *key[1][1:]), *key[2:])
                entry = self._graphs.get(candidate)
                if entry is None:
                    continue
                graph, static_x, static_s, static_out, _retained = entry
                static_x[:batch].copy_(x)
                static_x[batch:].zero_()
                static_s[:batch].copy_(s)
                static_s[batch:].zero_()
                graph.replay()
                return (static_out[:batch, emit_start:] if emit_start > 0 else static_out[:batch]).clone()

        # Do not evict one graph from a live shared pool to capture a new shape.
        if len(self._graphs) >= self._max_graphs:
            out = self._decode_fn(
                x if x.is_contiguous() else x.contiguous(),
                s if s.is_contiguous() else s.contiguous(),
                finalize=finalize,
            )
            return out[:, emit_start:] if emit_start > 0 else out

        if not self._precapturing and self._capture_after > 1:
            count = self._seen.get(key, 0) + 1
            self._seen[key] = count
            self._seen.move_to_end(key)
            if len(self._seen) > 512:
                self._seen.popitem(last=False)
            if count < self._capture_after:
                out = self._decode_fn(
                    x if x.is_contiguous() else x.contiguous(),
                    s if s.is_contiguous() else s.contiguous(),
                    finalize=finalize,
                )
                return out[:, emit_start:] if emit_start > 0 else out

        try:
            out = self._capture(key, x, s, finalize, current)
            return out[:, emit_start:] if emit_start > 0 else out
        except torch.OutOfMemoryError:
            self._disable()
            if self._precapturing:
                raise
            logger.warning("Insufficient memory for CausalHiFT graph capture, using eager decode")
        # The failed capture's traceback must release its tensors before retry.
        out = self._decode_fn(
            x if x.is_contiguous() else x.contiguous(),
            s if s.is_contiguous() else s.contiguous(),
            finalize=finalize,
        )
        return out[:, emit_start:] if emit_start > 0 else out

    def _capture(
        self,
        key: tuple[Any, ...],
        x: torch.Tensor,
        s: torch.Tensor,
        finalize: bool,
        current: torch.cuda.Stream,
        *,
        warmup_iters: int = 2,
        prime_on_current: bool = True,
        replay_after_capture: bool = True,
    ) -> torch.Tensor:
        dev = x.device.index
        if dev not in self._streams:
            pool = torch.cuda.graph_pool_handle()
            self._streams[dev] = (current, torch.cuda.Stream(device=x.device))
            self._pools[dev] = pool
        _, side_stream = self._streams[dev]
        x_c = x if x.is_contiguous() else x.contiguous()
        s_c = s if s.is_contiguous() else s.contiguous()
        # Prime ISTFT and cuDNN on the device's own capture stream. PyTorch's
        # implicit capture stream may have been initialized on another device.
        if prime_on_current:
            self._decode_fn(x_c, s_c, finalize=finalize)
        side_stream.wait_stream(current)
        try:
            with torch.cuda.stream(side_stream):
                for _ in range(max(1, int(warmup_iters))):
                    self._decode_fn(x_c, s_c, finalize=finalize)
        finally:
            # A failed warmup can still have queued reads of the caller's inputs.
            current.wait_stream(side_stream)

        with torch.inference_mode(False), torch.no_grad():
            static_x = x_c.detach().clone()
            static_s = s_c.detach().clone()
        graph = torch.cuda.CUDAGraph()
        with (
            retain_istft_tensors() as retained,
            pause_gc_during_capture(),
            torch.cuda.graph(graph, pool=self._pools[dev], stream=side_stream),
        ):
            static_out = self._decode_fn(static_x, static_s, finalize=finalize)
        if replay_after_capture:
            graph.replay()
        self._graphs[key] = (graph, static_x, static_s, static_out, retained)
        self._seen.pop(key, None)
        return static_out.clone() if replay_after_capture else static_out

    def precapture_terminal_lanes(
        self,
        device: torch.device,
        keys: list[tuple[Any, ...]],
        *,
        num_lanes: int = 8,
    ) -> None:
        """Clone captured B=1 terminal graphs into independent per-lane pools for multi-stream replay."""
        if self._disabled or self._terminal_active or num_lanes <= 1 or device.type != "cuda":
            return
        dev_idx = torch.accelerator.current_device_index() if device.index is None else device.index
        valid_keys = [k for k in keys if k in self._graphs and k[5] == dev_idx and k[0][0] == 1 and k[1][0] == 1]
        if not valid_keys:
            return
        with torch.accelerator.device_index(dev_idx):
            primary = self._streams.get(dev_idx)
            if (
                primary is None
                or torch.cuda.current_stream(device) != primary[0]
                or torch.cuda.is_current_stream_capturing()
            ):
                return
        self._clear_terminal_lanes()

        extra_lanes: list[_CausalHiFTDecodeGraphWrapper] = []
        try:
            with torch.accelerator.device_index(dev_idx):
                current = torch.cuda.current_stream(device)
                streams = [torch.cuda.Stream(device=device) for _ in range(num_lanes)]
                for _ in range(num_lanes - 1):
                    lane = _CausalHiFTDecodeGraphWrapper(
                        self._decode_fn,
                        max_graphs=max(len(valid_keys), 1),
                        capture_after=1,
                    )
                    lane._precapturing = True
                    extra_lanes.append(lane)
                    for key in valid_keys:
                        x_shape, s_shape, x_dtype, s_dtype, finalize, _ = key[:6]
                        x = torch.zeros(x_shape, device=device, dtype=x_dtype)
                        s = torch.zeros(s_shape, device=device, dtype=s_dtype)
                        lane._capture(
                            key,
                            x,
                            s,
                            finalize,
                            current,
                            warmup_iters=1,
                            prime_on_current=False,
                            replay_after_capture=False,
                        )
                    lane._precapturing = False
            self._extra_lanes = extra_lanes
            self._lane_streams[dev_idx] = streams
        except torch.OutOfMemoryError:
            for lane in extra_lanes:
                lane._disable()
            logger.warning(
                "Insufficient VRAM for %d-lane terminal CausalHiFT graphs, keeping single-lane pool",
                num_lanes,
            )

    def get_terminal_lanes(
        self,
        device: torch.device,
    ) -> tuple[list[_CausalHiFTDecodeGraphWrapper], list[torch.cuda.Stream]] | None:
        """Return ``(lanes, streams)`` if concurrent B=1 multi-lane replay is safe on ``device``."""
        if self._disabled or self._terminal_active or not self._extra_lanes or device.type != "cuda":
            return None
        dev_idx = torch.accelerator.current_device_index() if device.index is None else device.index
        streams = self._lane_streams.get(dev_idx)
        if not streams or len(streams) != len(self._extra_lanes) + 1:
            return None
        with torch.accelerator.device_index(dev_idx):
            if torch.cuda.is_current_stream_capturing():
                return None
            primary = self._streams.get(dev_idx)
            if primary is None or torch.cuda.current_stream(device) != primary[0]:
                return None
        return [self, *self._extra_lanes], streams

    def precapture_batches(
        self, device: torch.device, max_batch: int, *, single_only: set[tuple[Any, ...]] | None = None
    ) -> None:
        """Expand observed B1 non-final shapes except those from serial-only decoding."""
        batches = _hift_batches(max_batch, dense=True)
        for key in list(self._graphs):
            if single_only and key in single_only:
                continue
            x, s, x_dtype, s_dtype, final, dev = key[:6]
            tail = key[6:]
            if final or dev != device.index or x[0] != 1 or s[0] != 1:
                continue
            for batch in batches:
                if len(self._graphs) >= self._max_graphs:
                    return
                mel, src = (batch, *x[1:]), (batch, *s[1:])
                if (mel, src, x_dtype, s_dtype, False, dev, *tail) in self._graphs:
                    continue
                self(torch.zeros(mel, device=device, dtype=x_dtype), torch.zeros(src, device=device, dtype=s_dtype))

    def precapture_nonfinal(
        self,
        bv: Any,
        device: torch.device,
        *,
        max_mel: int,
        max_batch: int,
        single_only: set[tuple[Any, ...]] | None = None,
    ) -> None:
        """Fill observed Step 1 width parities and expand batchable keys in the existing pool."""
        if self._disabled or max_batch < 2 or len(self._graphs) >= self._max_graphs:
            return
        keys = [
            k
            for k in self._graphs
            if k[5] == device.index
            and not k[4]
            and len(k[0]) == len(k[1]) == 3
            and k[0][0] == k[1][0] == 1
            and not (single_only and k in single_only)
        ]
        if not keys:
            return
        hop = getattr(bv, "hop", None)
        if (
            getattr(bv, "_supports_step1_padding", False) is True
            and isinstance(hop, Integral)
            and hop > 0
            and all(k[0][2] > 0 and k[1][2] == k[0][2] * hop for k in keys)
        ):
            hop = int(hop)
            max_dec_len = int(bv.history + min(max_mel, bv.block_frames) + bv.decoder_right)
            max_key = max(keys, key=lambda k: k[0][2])
            x, src, xd, sd, _, dev = max_key[:6]
            tail = max_key[6:]
            widths = {k[0][2] for k in keys if (k[0][:2], k[1][:2], k[2], k[3]) == (x[:2], src[:2], xd, sd)}
            for parity in (0, 1):
                first = min((w for w in widths if w % 2 == parity), default=max_dec_len + 1)
                for width in range(first, max_dec_len + 1, 2):
                    if len(self._graphs) >= self._max_graphs:
                        return
                    key = ((*x[:2], width), (*src[:2], width * hop), xd, sd, False, dev, *tail)
                    if key in self._graphs:
                        continue
                    self(torch.zeros(key[0], device=device, dtype=xd), torch.zeros(key[1], device=device, dtype=sd))
                    if key in self._graphs:
                        keys.append(key)

        batches = _hift_batches(max_batch, dense=False)
        for k in sorted(keys, key=lambda item: item[0][2]):
            x, src, xd, sd, _, dev = k[:6]
            tail = k[6:]
            for b in batches:
                if len(self._graphs) >= self._max_graphs:
                    return
                mel_shape, src_shape = (b, *x[1:]), (b, *src[1:])
                if (mel_shape, src_shape, xd, sd, False, dev, *tail) not in self._graphs:
                    self(
                        torch.zeros(mel_shape, device=device, dtype=xd), torch.zeros(src_shape, device=device, dtype=sd)
                    )


def _is_real_cuda_decoder(decoder: Any) -> bool:
    flow = getattr(decoder, "flow", None)
    hift = getattr(decoder, "hift", None)
    if not isinstance(flow, nn.Module) or not isinstance(hift, nn.Module):
        return False
    flow_param = next(flow.parameters(), None)
    hift_param = next(hift.parameters(), None)
    return (
        flow_param is not None
        and hift_param is not None
        and flow_param.device.type == "cuda"
        and hift_param.device.type == "cuda"
    )


def _source_harmonics(model: Any, f0: torch.Tensor) -> torch.Tensor:
    """Share harmonic indices across serial and batched synthesis, including outside inference mode."""
    harm_cache = getattr(model, "_cached_harmonics", None)
    if not isinstance(harm_cache, dict):
        harm_cache = {}
        model._cached_harmonics = harm_cache
    harm_key = (f0.device, f0.dtype, int(model.nb_harmonics))
    harmonics = harm_cache.get(harm_key)
    if harmonics is None:
        with torch.inference_mode(False):
            harmonics = torch.arange(1, model.nb_harmonics + 2, device=f0.device, dtype=f0.dtype)
        harm_cache[harm_key] = harmonics
    return harmonics


class _FastBvSourceGraphWrapper:
    """Bit-exact (0-ULP) CUDA Graph wrapper for singleton ``_fast_bv_source``."""

    def __init__(self, *, max_graphs: int = 32, capture_after: int = 16) -> None:
        self._max_graphs = max(0, int(max_graphs))
        self._capture_after = max(1, int(capture_after))
        self._precapturing = False
        self._disabled = False
        self._graphs: dict[
            tuple[Any, ...],
            tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self._hits: OrderedDict[tuple[Any, ...], int] = OrderedDict()
        self._pools: dict[int, Any] = {}
        self._streams: dict[int, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}

    def _disable(self) -> None:
        self._disabled = True
        for primary, side in self._streams.values():
            primary.synchronize()
            side.synchronize()
        for entry in self._graphs.values():
            graph = entry[0]
            if hasattr(graph, "reset"):
                graph.reset()
        self._graphs.clear()
        self._pools.clear()
        self._streams.clear()
        self._hits.clear()

    @staticmethod
    def _run_eager(
        model: Any,
        f0: torch.Tensor,
        phase: torch.Tensor,
        noise: torch.Tensor,
        *,
        hop: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        osc = model.m_source.l_sin_gen
        harmonics = _source_harmonics(model, f0)
        increments = (f0[:, :, None] * harmonics / model.sampling_rate).remainder(1)
        cycles = increments.double().cumsum(dim=1) * hop + phase
        next_phase = cycles[:, -1:].remainder(1)
        sine = (cycles.remainder(1) * (2 * math.pi)).sin().to(f0).repeat_interleave(hop, dim=1)
        voiced = (f0[:, :, None] > osc.voiced_threshold).to(f0).repeat_interleave(hop, dim=1)
        noise_amplitude = voiced * osc.noise_std + (1 - voiced) * osc.sine_amp / 3
        excitation = sine * osc.sine_amp * voiced + noise_amplitude * noise
        out = model.m_source.l_tanh(model.m_source.l_linear(excitation)).transpose(1, 2)
        return out, next_phase

    def __call__(
        self,
        model: Any,
        f0: torch.Tensor,
        phase: torch.Tensor,
        noise: torch.Tensor,
        *,
        hop: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if (
            self._disabled
            or self._max_graphs <= 0
            or not f0.is_cuda
            or torch.version.hip is not None
            or f0.ndim != 2
            or int(f0.shape[0]) != 1
            or int(f0.shape[1]) <= 0
            or torch.is_grad_enabled()
        ):
            return None
        dev_idx = 0 if f0.device.index is None else int(f0.device.index)
        with torch.accelerator.device_index(dev_idx):
            current_stream = torch.cuda.current_stream(f0.device)
            streams = self._streams.get(dev_idx)
            if torch.cuda.is_current_stream_capturing() or (streams is not None and current_stream != streams[0]):
                return None
            key = (
                int(f0.shape[1]),
                f0.dtype,
                int(model.nb_harmonics) + 1,
                int(hop),
                dev_idx,
                _cuda_precision_amp_key(),
            )
            entry = self._graphs.get(key)
            if entry is not None:
                graph, static_f0, static_phase, static_noise, static_out, static_next_phase = entry
                static_f0.copy_(f0)
                static_phase.copy_(phase)
                static_noise.copy_(noise)
                graph.replay()
                return static_out.clone(), static_next_phase.clone()

            if len(self._graphs) >= self._max_graphs:
                return None
            if not self._precapturing:
                hits = self._hits.get(key, 0) + 1
                self._hits[key] = hits
                self._hits.move_to_end(key)
                if len(self._hits) > 512:
                    self._hits.popitem(last=False)
                if hits < self._capture_after:
                    return None

            try:
                if streams is None:
                    cap_stream = create_cuda_stream(f0.device)
                    pool = torch.cuda.graph_pool_handle()
                    self._streams[dev_idx] = (current_stream, cap_stream)
                    self._pools[dev_idx] = pool
                else:
                    _, cap_stream = streams
                    pool = self._pools[dev_idx]
                with torch.inference_mode(False), torch.no_grad():
                    static_f0 = f0.detach().clone()
                    static_phase = phase.detach().clone()
                    static_noise = noise.detach().clone()
                    # Prime lazily cached harmonics buffer on the current stream before capture.
                    _source_harmonics(model, static_f0)
                    cap_stream.wait_stream(current_stream)
                    try:
                        with torch.cuda.stream(cap_stream):
                            self._run_eager(model, static_f0, static_phase, static_noise, hop=hop)
                        cap_stream.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with pause_gc_during_capture(), torch.cuda.graph(graph, pool=pool, stream=cap_stream):
                            static_out, static_next_phase = self._run_eager(
                                model, static_f0, static_phase, static_noise, hop=hop
                            )
                    finally:
                        current_stream.wait_stream(cap_stream)
                self._graphs[key] = (graph, static_f0, static_phase, static_noise, static_out, static_next_phase)
                self._hits.pop(key, None)
                static_f0.copy_(f0)
                static_phase.copy_(phase)
                static_noise.copy_(noise)
                graph.replay()
                return static_out.clone(), static_next_phase.clone()
            except torch.OutOfMemoryError:
                self._disable()
                return None
            except Exception:
                logger.warning("Falling back to eager _fast_bv_source after CUDA graph capture failure", exc_info=True)
                self._disable()
                return None


def _fast_bv_source(self_bv: Any, f0: torch.Tensor, frame_offset: int) -> torch.Tensor:
    """Synthesize excitation using the original phase math and a periodic device noise table."""
    osc = self_bv.model.m_source.l_sin_gen
    self_bv._observe(cumsum_frames=f0.shape[-1])
    table = osc.sine_waves
    table_len = int(table.shape[1])
    n_samples = int(f0.shape[1]) * self_bv.hop
    start = (frame_offset * self_bv.hop) % table_len
    if start + n_samples <= table_len:
        noise_slice = table[:, start : start + n_samples]
        noise = (
            noise_slice if (noise_slice.device == f0.device and noise_slice.dtype == f0.dtype) else noise_slice.to(f0)
        )
    else:
        positions = torch.arange(start, start + n_samples, device=table.device).remainder(table_len)
        noise = table[:, positions].to(f0)

    source_graph = getattr(self_bv, "_source_graph_wrapper", None)
    if (
        isinstance(source_graph, _FastBvSourceGraphWrapper)
        and f0.is_cuda
        and f0.ndim == 2
        and int(f0.shape[0]) == 1
        and noise.device == f0.device
        and noise.dtype == f0.dtype
        and not nn.modules.module._global_forward_hooks
        and not nn.modules.module._global_forward_pre_hooks
    ):
        l_linear = getattr(self_bv.model.m_source, "l_linear", None)
        l_tanh = getattr(self_bv.model.m_source, "l_tanh", None)
        if (
            l_linear is not None
            and l_tanh is not None
            and not getattr(l_linear, "_forward_hooks", None)
            and not getattr(l_linear, "_forward_pre_hooks", None)
            and not getattr(l_tanh, "_forward_hooks", None)
            and not getattr(l_tanh, "_forward_pre_hooks", None)
        ):
            phase = self_bv.cache["phase"]
            if (
                isinstance(phase, torch.Tensor)
                and phase.device == f0.device
                and phase.dtype == torch.float64
                and phase.shape == (1, 1, int(self_bv.model.nb_harmonics) + 1)
            ):
                graphed = source_graph(self_bv.model, f0, phase, noise, hop=self_bv.hop)
                if graphed is not None:
                    out, next_phase = graphed
                    self_bv.cache["phase"] = next_phase
                    return out

    harmonics = _source_harmonics(self_bv.model, f0)
    increments = (f0[:, :, None] * harmonics / self_bv.model.sampling_rate).remainder(1)
    cycles = increments.double().cumsum(dim=1) * self_bv.hop + self_bv.cache["phase"]
    self_bv.cache["phase"] = cycles[:, -1:].remainder(1).clone()
    sine = (cycles.remainder(1) * (2 * math.pi)).sin().to(f0).repeat_interleave(self_bv.hop, dim=1)
    voiced = (f0[:, :, None] > osc.voiced_threshold).to(f0).repeat_interleave(self_bv.hop, dim=1)
    noise_amplitude = voiced * osc.noise_std + (1 - voiced) * osc.sine_amp / 3
    excitation = sine * osc.sine_amp * voiced + noise_amplitude * noise
    return self_bv.model.m_source.l_tanh(self_bv.model.m_source.l_linear(excitation)).transpose(1, 2)


def _optimize_causal_hift(
    decoder: Any,
    *,
    block_frames: int = DEFAULT_CAUSAL_HIFT_BLOCK_FRAMES,
    fp32_f0: bool = True,
    use_cuda_graph: bool = True,
    max_graphs: int = 1024,
) -> None:
    """Accelerate ``CausalHiFTGenerator`` and ``BoundedVocoder`` in place on CUDA."""
    from stepaudio2.causal_vocoder import convolution as causal_conv_mod
    from stepaudio2.causal_vocoder.bounded_vocoder import BoundedVocoder
    from stepaudio2.causal_vocoder.f0_predictor import CausalConvRNNF0Predictor
    from stepaudio2.causal_vocoder.generator import CausalHiFTGenerator

    hift = decoder.hift
    device = next(hift.parameters()).device

    # 1. Construct BoundedVocoder(block_frames=64) BEFORE changing f0_predictor dtype,
    #    because BoundedVocoder.__init__ calls self.model.f0_predictor.double().
    decoder.bounded_vocoder = BoundedVocoder(hift, block_frames=max(16, int(block_frames)))
    decoder.bounded_vocoder._supports_step1_padding = (
        type(hift) is CausalHiFTGenerator and type(hift.f0_predictor) is CausalConvRNNF0Predictor
    )

    # 2. Remove all weight_norm parametrizations (modern parametrize + legacy).
    removed_wn = 0
    for module in hift.modules():
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
            removed_wn += 1
        else:
            try:
                torch.nn.utils.remove_weight_norm(module)
                removed_wn += 1
            except ValueError:
                pass

    # 3. Replace CPU-zero H2D padding in exact CausalConv1d (not subclasses) with GPU F.pad.
    causal_conv_cls = getattr(causal_conv_mod, "CausalConv1d", None)
    patched_convs = 0
    if causal_conv_cls is not None:
        for module in hift.modules():
            if type(module) is causal_conv_cls:

                def _fast_causal_conv_forward(self_m, x: torch.Tensor, cache: torch.Tensor | None = None):
                    if cache is None or cache.size(2) == 0:
                        pad = (self_m.causal_padding, 0) if self_m.causal_type == "left" else (0, self_m.causal_padding)
                        x = F.pad(x, pad)
                    else:
                        x = (
                            torch.cat((cache, x), dim=2)
                            if self_m.causal_type == "left"
                            else torch.cat((x, cache), dim=2)
                        )
                    return nn.Conv1d.forward(self_m, x)

                module.forward = _fast_causal_conv_forward.__get__(module, type(module))
                patched_convs += 1

    # 3b. Fuse FP32 Snake activations with the exact 0-ULP IEEE-754 Triton kernel.
    fused_snakes = patch_causal_hift_snakes(hift)

    # 4. Keep stft_window resident on GPU and use host-sync-free overlap_add_istft.
    if hasattr(hift, "stft_window") and isinstance(hift.stft_window, torch.Tensor):
        hift.stft_window = hift.stft_window.to(device=device, dtype=torch.float32)
        n_fft = int(hift.istft_params["n_fft"])
        hop_len = int(hift.istft_params["hop_len"])
        stft_win = hift.stft_window
        envelopes: OrderedDict[tuple, Any] = OrderedDict()

        def _fast_istft(magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
            magnitude = torch.clip(magnitude, max=1e2)
            real = magnitude * torch.cos(phase)
            imag = magnitude * torch.sin(phase)
            spec = torch.complex(real.float(), imag.float())
            return overlap_add_istft(
                spec,
                n_fft=n_fft,
                hop_length=hop_len,
                window=stft_win,
                win_length=n_fft,
                padding="center",
                check_nola=True,
                envelopes=envelopes,
            )

        hift._istft = _fast_istft

    # 5. Run f0_predictor convolutions in FP32 while keeping BoundedVocoder phase cumsum FP64.
    if fp32_f0 and hasattr(hift, "f0_predictor"):
        hift.f0_predictor.float()
        orig_f0_forward = hift.f0_predictor.forward
        f0_runner: Any = (
            _F0PredictorGraphWrapper(orig_f0_forward, max_graphs=min(1024, max(256, int(max_graphs))), capture_after=16)
            if use_cuda_graph
            else orig_f0_forward
        )

        def _f0_fp32_to_fp64(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            return f0_runner(x.float(), *args, **kwargs).double()

        hift._raw_fp32_f0_predictor = f0_runner
        hift.f0_predictor.forward = _f0_fp32_to_fp64

    # 5b. Keep SineGen2's static noise table resident on GPU and use a zero-copy
    #     contiguous slice in BoundedVocoder._source so neither _vocode_single nor
    #     _batched_vocode_nonfinal triggers CPU gather + blocking pageable H2D copies.
    m_source = getattr(hift, "m_source", None)
    oscillator = getattr(m_source, "l_sin_gen", None)
    sine_waves = getattr(oscillator, "sine_waves", None)
    gpu_sine_waves = False
    if isinstance(sine_waves, torch.Tensor):
        if sine_waves.device != device:
            try:
                with torch.inference_mode(False):
                    oscillator.sine_waves = sine_waves.to(device=device)
                gpu_sine_waves = True
            except torch.OutOfMemoryError:
                logger.warning("Insufficient VRAM for GPU sine_waves table, keeping CPU fallback")
        else:
            gpu_sine_waves = True

    if gpu_sine_waves and hasattr(decoder.bounded_vocoder, "_source"):
        bv_instance = decoder.bounded_vocoder
        bv_instance._source = _fast_bv_source.__get__(bv_instance, type(bv_instance))
        if use_cuda_graph and device.type == "cuda":
            src_wrapper = _FastBvSourceGraphWrapper(max_graphs=64, capture_after=16)
            bv_instance._source_graph_wrapper = src_wrapper
            hift._source_graph_wrapper = src_wrapper

    # 5c. Accelerate strict IEEE-754 FP32 CausalConv1d / ResBlocks / Upsample convs via Triton.
    fused_convs = patch_causal_hift_convs(hift)

    # 6. Capture CUDA graphs for CausalHiFTGenerator.decode.
    # Require 16 live hits before capturing un-warmed oddball tail shapes so
    # one-off final lengths run eager (~10ms) instead of stalling ~105ms.
    if use_cuda_graph and hasattr(hift, "decode"):
        hift.decode = _CausalHiFTDecodeGraphWrapper(hift.decode, max_graphs=max_graphs, capture_after=16)

    logger.info(
        "MiniCPM-o 5.5 CausalHiFT optimized on %s "
        "(block_frames=%d, removed_wn=%d, gpu_fpad_convs=%d, fused_snakes=%d, fused_convs=%d, "
        "fp32_f0=%s, gpu_sine_waves=%s, cuda_graph=%s)",
        device,
        decoder.bounded_vocoder.block_frames,
        removed_wn,
        patched_convs,
        fused_snakes,
        fused_convs,
        fp32_f0,
        gpu_sine_waves,
        use_cuda_graph,
    )


def _new_bounded_vocoder_cache(bounded_vocoder: Any) -> dict[str, torch.Tensor]:
    """Allocate a fresh per-turn BoundedVocoder cache dict without mutating shared state."""
    model = bounded_vocoder.model
    parameter = model.conv_pre.weight
    cache = {
        "mel": parameter.new_zeros(1, model.conv_pre.in_channels, 0),
        "source": parameter.new_zeros(1, 1, 0),
        "phase": torch.zeros(1, 1, model.nb_harmonics + 1, dtype=torch.float64, device=parameter.device),
        **{
            name: torch.zeros(1, dtype=torch.long)
            for name in ("mel_offset", "source_offset", "source_end", "speech_offset", "finalized")
        },
    }
    cache["first_chunk"] = torch.ones(1, dtype=torch.long)
    cache["gate_pos"] = torch.zeros(1, dtype=torch.long)
    return cache


def _apply_prefix_mel_floor(chunk_mel: torch.Tensor, mel_floor: int) -> tuple[torch.Tensor, int]:
    """Flatten the armed number of leading mel frames into silence."""
    frames = min(int(mel_floor), int(chunk_mel.shape[2]))
    next_floor = max(int(mel_floor) - frames, 0)
    if frames <= 0:
        return chunk_mel, next_floor
    mel = chunk_mel.clone()
    mel[:, :, :frames] = mel.amin(dim=2, keepdim=True)
    return mel, next_floor


_PREFIX_WAVE_NOTCH_CACHE_LOCK = threading.Lock()
_PREFIX_WAVE_NOTCH_CACHE: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
_PREFIX_WAVE_NOTCH_CACHE_MAX = 64


def _get_prefix_wave_notch_gain(
    device: torch.device,
    dtype: torch.dtype,
    before: int,
    produced: int,
    centre: float,
    half: float,
) -> torch.Tensor:
    """Return cached exact-0-ULP FP64-derived prefix wave notch gain window."""
    key = (device.type, device.index, dtype, int(before), int(produced), float(centre), float(half))
    is_capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if not is_capturing:
        with _PREFIX_WAVE_NOTCH_CACHE_LOCK:
            cached = _PREFIX_WAVE_NOTCH_CACHE.get(key)
            if cached is not None:
                _PREFIX_WAVE_NOTCH_CACHE.move_to_end(key)
                return cached
    with torch.inference_mode(False):
        pos = torch.arange(before, before + produced, device=device, dtype=torch.float64)
        gain = (0.5 - 0.5 * torch.cos(torch.pi * ((pos - centre).abs() / half).clamp(0.0, 1.0))).to(dtype)
    if not is_capturing:
        with _PREFIX_WAVE_NOTCH_CACHE_LOCK:
            _PREFIX_WAVE_NOTCH_CACHE[key] = gain
            _PREFIX_WAVE_NOTCH_CACHE.move_to_end(key)
            while len(_PREFIX_WAVE_NOTCH_CACHE) > _PREFIX_WAVE_NOTCH_CACHE_MAX:
                _PREFIX_WAVE_NOTCH_CACHE.popitem(last=False)
    return gain


def _apply_vocode_postprocess(
    speech: torch.Tensor,
    cache: dict[str, torch.Tensor],
    *,
    last_chunk: bool,
    was_first: bool,
    source_cache_len: int,
    hop_samples: int,
    prefix_wave_notch: tuple[float, float] | None,
) -> torch.Tensor:
    """Apply onset zero-pad and prefix wave notch matching ``Token2wav._stream_vocode``."""
    produced = int(speech.shape[-1])
    fresh = False
    if produced and was_first:
        cache["first_chunk"].zero_()
        if not last_chunk:
            silence = speech.new_zeros(1, source_cache_len)
            speech = torch.cat([silence, speech], dim=1)
            fresh = True

    if prefix_wave_notch is None or "gate_pos" not in cache:
        return speech
    n = int(speech.shape[-1])
    if n == 0 or produced <= 0:
        return speech
    before = int(cache["gate_pos"].item())
    cache["gate_pos"] += produced
    centre_frames, half_frames = (float(v) for v in prefix_wave_notch)
    centre = centre_frames * hop_samples
    half = half_frames * hop_samples
    if half <= 0 or before >= centre + half or before + produced <= centre - half:
        return speech
    gain = _get_prefix_wave_notch_gain(speech.device, speech.dtype, before, produced, centre, half)
    if not fresh:
        speech = speech.clone()
    speech[:, n - produced :].mul_(gain)
    return speech


def _copy_vocoder_cache(cache: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """BoundedVocoder replaces histories and phase but mutates counters in place."""
    return {key: value if key in ("mel", "source", "phase") else value.clone() for key, value in cache.items()}


def _vocode_single(
    bv: Any,
    chunk_mel: torch.Tensor,
    hift_cache: dict[str, torch.Tensor],
    *,
    last_chunk: bool,
    source_cache_len: int,
    hop_samples: int,
    prefix_wave_notch: tuple[float, float] | None,
) -> torch.Tensor:
    prev_cache = getattr(bv, "cache", None)
    bv.cache = hift_cache
    try:
        was_first = bool(hift_cache["first_chunk"].item())
        speech = bv.stream(chunk_mel, finalize=last_chunk)
        return _apply_vocode_postprocess(
            speech,
            hift_cache,
            last_chunk=last_chunk,
            was_first=was_first,
            source_cache_len=source_cache_len,
            hop_samples=hop_samples,
            prefix_wave_notch=prefix_wave_notch,
        )
    finally:
        bv.cache = prev_cache


def _vocode_process_shape(
    bounded_vocoder: Any,
    cache: dict[str, torch.Tensor],
    frames: int,
    *,
    finalize: bool,
) -> tuple[int, int, int, int, int, int] | None:
    """Return the relative ``_process`` shape key for a row, or ``None`` if ineligible."""
    block_frames = bounded_vocoder.block_frames
    hop = bounded_vocoder.hop
    f0_left = bounded_vocoder.f0_left
    f0_right = bounded_vocoder.f0_right
    history = bounded_vocoder.history
    decoder_right = bounded_vocoder.decoder_right
    if frames < 0 or frames > block_frames or bool(cache["finalized"].item()):
        return None
    if not finalize and frames == 0:
        return None
    mel_offset = int(cache["mel_offset"].item())
    source_end = int(cache["source_end"].item())
    emitted = int(cache["speech_offset"].item()) // hop
    received = mel_offset + int(cache["mel"].shape[-1]) + frames
    available_source = max(0, received - (0 if finalize else f0_right))
    f0_delta = available_source - source_end
    if f0_delta <= 0 or f0_delta > block_frames:
        return None
    f0_start = max(0, source_end - f0_left)
    f0_in_len = received - f0_start
    f0_slice = source_end - f0_start
    available_speech = max(0, available_source - (0 if finalize else decoder_right))
    speech_delta = available_speech - emitted
    if speech_delta <= 0:
        return None
    dec_start = max(0, emitted - history)
    dec_in_len = available_source - dec_start
    dec_emit = emitted - dec_start
    return (f0_in_len, f0_delta, f0_slice, dec_in_len, dec_emit, speech_delta)


def _stack_or_view_dim0(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Return a zero-copy contiguous dim-0 view if ``tensors`` are consecutive slices of one buffer."""
    count = len(tensors)
    if count == 1:
        return tensors[0]
    first = tensors[0]
    if first.ndim >= 1 and int(first.shape[0]) == 1 and first.numel() > 0 and first.is_contiguous():
        target_shape = (count, *first.shape[1:])
        s0 = first.stride()
        step = s0[0]
        # is_contiguous() ignores singleton strides, including zero for an expanded row.
        if step != first.numel():
            return torch.cat(tensors, dim=0)
        storage = first.untyped_storage()
        base_ptr = storage.data_ptr()
        off0 = first.storage_offset()
        ok = True
        for i in range(1, count):
            t = tensors[i]
            if (
                t.shape != first.shape
                or t.dtype != first.dtype
                or t.device != first.device
                or t.untyped_storage().data_ptr() != base_ptr
                or t.stride() != s0
                or t.storage_offset() != off0 + i * step
            ):
                ok = False
                break
        if ok:
            numel_total = count * step
            if off0 + numel_total <= storage.nbytes() // first.element_size():
                return torch.as_strided(first, target_shape, s0, off0)
    return torch.cat(list(tensors), dim=0)


def _stack_or_view_flat(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Return a zero-copy 1D contiguous view if ``tensors`` are consecutive 1D slices of one buffer."""
    count = len(tensors)
    if count == 1:
        return tensors[0]
    first = tensors[0]
    if first.ndim == 1 and first.numel() > 0 and first.is_contiguous():
        storage = first.untyped_storage()
        base_ptr = storage.data_ptr()
        off0 = first.storage_offset()
        running = int(first.numel())
        ok = True
        for i in range(1, count):
            t = tensors[i]
            if (
                t.ndim != 1
                or not t.is_contiguous()
                or t.dtype != first.dtype
                or t.device != first.device
                or t.untyped_storage().data_ptr() != base_ptr
                or t.storage_offset() != off0 + running
            ):
                ok = False
                break
            running += int(t.numel())
        if ok and (running == 0 or off0 + running <= storage.nbytes() // first.element_size()):
            return torch.as_strided(first, (running,), (1,), off0)
    return torch.cat(list(tensors), dim=0)


def _synthesize_batched_harmonic_source(
    model: Any,
    f0_new: torch.Tensor,
    caches: list[dict[str, torch.Tensor]],
    source_ends: list[int],
    *,
    hop: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP64 accumulated phase cycles and ``[B, 1, T * hop]`` harmonic excitation."""
    oscillator = model.m_source.l_sin_gen
    table = oscillator.sine_waves  # [1, table_len, nb_harmonics + 1]
    table_len = int(table.shape[1])
    h_dim = int(model.nb_harmonics) + 1
    batch_size = int(f0_new.shape[0])
    t_dim = int(f0_new.shape[1])

    if (
        f0_new.is_cuda
        and f0_new.dtype == torch.float32
        and f0_new.ndim == 2
        and batch_size > 0
        and t_dim > 0
        and hop > 0
        and 1 <= h_dim <= 16
        and table_len > 0
        and isinstance(table, torch.Tensor)
        and table.device == f0_new.device
        and table.dtype == torch.float32
        and table.ndim == 3
        and table.shape[0] == 1
        and table.shape[2] == h_dim
        and not torch.is_grad_enabled()
    ):
        l_linear = getattr(model.m_source, "l_linear", None)
        l_tanh = getattr(model.m_source, "l_tanh", None)
        if (
            type(l_linear) is nn.Linear
            and l_linear.bias is not None
            and l_linear.weight.device == f0_new.device
            and l_linear.weight.dtype == torch.float32
            and tuple(l_linear.weight.shape) == (1, h_dim)
            and l_linear.bias.device == f0_new.device
            and l_linear.bias.dtype == torch.float32
            and tuple(l_linear.bias.shape) == (1,)
            and not l_linear._forward_hooks
            and not l_linear._forward_pre_hooks
            and type(l_tanh) is nn.Tanh
            and not l_tanh._forward_hooks
            and not l_tanh._forward_pre_hooks
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
        ):
            kernels = _get_harmonic_triton_kernels()
            if kernels is not None:
                phase_kernel, excite_kernel = kernels
                phases = _stack_or_view_dim0([cache["phase"] for cache in caches])
                if phases.device == f0_new.device and phases.shape == (batch_size, 1, h_dim):
                    f0_c = f0_new.contiguous()
                    ph_c = phases.to(dtype=torch.float64).contiguous()
                    table_2d = table[0].contiguous()
                    w_1d = l_linear.weight.reshape(h_dim).contiguous()
                    b_1d = l_linear.bias.reshape(1).contiguous()
                    offset_vals = [(src_end * hop) % table_len for src_end in source_ends]
                    if not torch.cuda.is_current_stream_capturing():
                        stager = getattr(model, "_harmonic_offset_stager", None)
                        if not isinstance(stager, DeviceStager):
                            stager = DeviceStager(dtype=torch.int64, slots=32, group=8, capacity=256)
                            try:
                                model._harmonic_offset_stager = stager
                            except AttributeError:
                                pass
                        sample_offsets = stager(offset_vals, table.device)
                    else:
                        sample_offsets = index_to_device(offset_vals, table.device, dtype=torch.long)
                    cycles = torch.empty((batch_size, t_dim, h_dim), device=f0_c.device, dtype=torch.float64)
                    sine_buf = torch.empty((batch_size, t_dim, h_dim), device=f0_c.device, dtype=torch.float32)
                    namp_buf = torch.empty((batch_size, t_dim), device=f0_c.device, dtype=torch.float32)
                    new_sources = torch.empty((batch_size, 1, t_dim * hop), device=f0_c.device, dtype=torch.float32)
                    with torch.accelerator.device_index(0 if f0_c.device.index is None else int(f0_c.device.index)):
                        phase_kernel[(batch_size,)](
                            f0_c,
                            ph_c,
                            cycles,
                            sine_buf,
                            namp_buf,
                            t_dim,
                            float(model.sampling_rate),
                            float(hop),
                            float(oscillator.voiced_threshold),
                            float(oscillator.sine_amp),
                            float(oscillator.noise_std),
                            float(oscillator.sine_amp / 3.0),
                            h_dim=h_dim,
                            num_warps=1,
                        )
                        block_s = 128
                        excite_kernel[((hop + block_s - 1) // block_s, t_dim, batch_size)](
                            sine_buf,
                            namp_buf,
                            table_2d,
                            sample_offsets,
                            w_1d,
                            b_1d,
                            new_sources,
                            t_dim,
                            table_len,
                            hop=hop,
                            h_dim=h_dim,
                            block_s=block_s,
                            num_warps=4,
                        )
                    return cycles, new_sources

    harmonics = _source_harmonics(model, f0_new)
    increments = (f0_new[:, :, None] * harmonics / model.sampling_rate).remainder(1)
    phases = _stack_or_view_dim0([cache["phase"] for cache in caches])  # [B, 1, nb_harmonics + 1]
    cycles = increments.double().cumsum(dim=1) * hop + phases

    sine = (cycles.remainder(1) * (2 * math.pi)).sin().to(f0_new).repeat_interleave(hop, dim=1)
    voiced = (f0_new[:, :, None] > oscillator.voiced_threshold).to(f0_new).repeat_interleave(hop, dim=1)
    noise_amp = voiced * oscillator.noise_std + (1 - voiced) * oscillator.sine_amp / 3

    sample_offsets = index_to_device(
        [(src_end * hop) % table_len for src_end in source_ends], table.device, dtype=torch.long
    )
    n_samples = int(sine.shape[1])
    steps_cache = getattr(model, "_cached_sample_steps", None)
    if not isinstance(steps_cache, dict):
        steps_cache = {}
        model._cached_sample_steps = steps_cache
    steps_key = (table.device, n_samples)
    sample_steps = steps_cache.get(steps_key)
    if sample_steps is None:
        with torch.inference_mode(False):
            sample_steps = torch.arange(n_samples, dtype=torch.long, device=table.device)
        if len(steps_cache) < 32:
            steps_cache[steps_key] = sample_steps
    positions = (sample_offsets[:, None] + sample_steps[None, :]).remainder(table_len)
    noise = table[0, positions].to(f0_new)
    excitation = sine * oscillator.sine_amp * voiced + noise_amp * noise
    new_sources = model.m_source.l_tanh(model.m_source.l_linear(excitation)).transpose(1, 2)  # [B, 1, T*hop]
    return cycles, new_sources


@torch.inference_mode()
def _batched_vocode_process_group(
    bounded_vocoder: Any,
    mels: list[torch.Tensor] | None,
    caches: list[dict[str, torch.Tensor]],
    *,
    finalize: bool,
    apply_postprocess: bool,
    source_cache_len: int = 0,
    hop_samples: int = 480,
    prefix_wave_notch: tuple[float, float] | None = None,
    _already_staged: bool = False,
) -> list[torch.Tensor] | None:
    """Run ``B > 1`` uniform-shape ``BoundedVocoder._process(finalize)`` steps in one GPU pass."""
    batch_size = len(caches)
    if batch_size <= 1 or (mels is not None and len(mels) != batch_size):
        return None
    hop = bounded_vocoder.hop
    f0_left = bounded_vocoder.f0_left
    f0_right = bounded_vocoder.f0_right
    history = bounded_vocoder.history
    decoder_right = bounded_vocoder.decoder_right
    model = bounded_vocoder.model

    if not (hasattr(model, "f0_predictor") and hasattr(model, "m_source") and hasattr(model, "decode")):
        return None

    # Validate uniform relative shapes across the batch in a single scalar-read pass.
    block_frames = bounded_vocoder.block_frames
    meta: list[tuple[int, int, int, int, int, int, int, int, bool]] = []
    shape_ref: tuple[int, int, int, int, int, int] | None = None
    ref_dev = mels[0].device if mels is not None else caches[0]["mel"].device
    uniform_rel = True
    mel_hist_ref: int | None = None
    src_hist_ref: int | None = None
    rel_key_ref: tuple[int, int, int, int, int, int] | None = None

    for idx, cache in enumerate(caches):
        mel = None if mels is None else mels[idx]
        c_mel = cache["mel"]
        if c_mel.device != ref_dev or c_mel.shape[0] != 1:
            return None
        if mel is not None:
            if mel.ndim != 3 or mel.shape[:2] != c_mel.shape[:2] or mel.device != ref_dev:
                return None
            frames = int(mel.shape[2])
        else:
            frames = 0
        if frames < 0 or frames > block_frames or bool(cache["finalized"].item()):
            return None
        if not finalize and frames == 0:
            return None
        mel_offset = int(cache["mel_offset"].item())
        source_offset = int(cache["source_offset"].item())
        source_end = int(cache["source_end"].item())
        emitted = int(cache["speech_offset"].item()) // hop
        mel_hist_len = int(c_mel.shape[-1])
        received = mel_offset + mel_hist_len + frames
        new_source_end = max(0, received - (0 if finalize else f0_right))
        f0_delta = new_source_end - source_end
        if f0_delta <= 0 or f0_delta > block_frames:
            return None
        f0_start = max(0, source_end - f0_left)
        f0_in_len = received - f0_start
        f0_slice = source_end - f0_start
        available_speech = max(0, new_source_end - (0 if finalize else decoder_right))
        speech_delta = available_speech - emitted
        if speech_delta <= 0:
            return None
        dec_start = max(0, emitted - history)
        dec_in_len = new_source_end - dec_start
        dec_emit = emitted - dec_start
        shape = (f0_in_len, f0_delta, f0_slice, dec_in_len, dec_emit, speech_delta)
        if shape_ref is None:
            shape_ref = shape
        elif shape != shape_ref:
            return None
        keep_mel = max(0, min(available_speech - history, new_source_end - f0_left))
        keep_source = max(0, available_speech - history)
        src_hist_len = int(cache["source"].shape[-1])
        rel_key = (
            f0_start - mel_offset,
            dec_start - mel_offset,
            new_source_end - mel_offset,
            (dec_start - source_offset) * hop,
            keep_mel - mel_offset,
            (keep_source - source_offset) * hop,
        )
        if mel_hist_ref is None:
            mel_hist_ref = mel_hist_len
            src_hist_ref = src_hist_len
            rel_key_ref = rel_key
        elif (
            mel_hist_len != mel_hist_ref
            or src_hist_len != src_hist_ref
            or rel_key != rel_key_ref
            or cache["source"].device != ref_dev
            or cache["source"].shape[:2] != caches[0]["source"].shape[:2]
        ):
            uniform_rel = False
        meta.append(
            (
                mel_offset,
                source_offset,
                source_end,
                emitted,
                f0_start,
                new_source_end,
                available_speech,
                dec_start,
                bool(cache["first_chunk"].item()),
            )
        )

    assert shape_ref is not None
    f0_in_len, f0_delta_ref, f0_slice_ref, dec_in_len, dec_emit_ref, speech_delta_ref = shape_ref

    # Uniform-shape steady fast path: replace ~5*B per-row cat/clone launches with
    # 4-6 batched tensor ops + zero-copy sibling views (exact bit-for-bit parity).
    if uniform_rel and rel_key_ref is not None:
        f0_rel, dec_mel_start, dec_mel_end, dec_src_start, keep_mel_rel, keep_src_rel = rel_key_ref
        mel_hist_batch = _stack_or_view_dim0([cache["mel"] for cache in caches])
        if mels is not None:
            mel_new_batch = _stack_or_view_dim0(mels)
            if mel_new_batch.dtype != torch.float32:
                mel_new_batch = mel_new_batch.float()
            full_mels = torch.cat((mel_hist_batch, mel_new_batch), dim=2)
        else:
            full_mels = mel_hist_batch

        with torch.amp.autocast(ref_dev.type, enabled=False):
            f0_batch_in = full_mels[:, :, f0_rel:]
            raw_f0 = getattr(model.f0_predictor, "_raw_fp32_f0_predictor", None) or getattr(
                model, "_raw_fp32_f0_predictor", None
            )
            if raw_f0 is not None:
                if not isinstance(raw_f0, _F0PredictorGraphWrapper) and not f0_batch_in.is_contiguous():
                    f0_batch_in = f0_batch_in.contiguous()
                f0_all = raw_f0(
                    f0_batch_in if f0_batch_in.dtype == torch.float32 else f0_batch_in.float(),
                    finalize=finalize,
                ).to(f0_batch_in)
            else:
                if not f0_batch_in.is_contiguous():
                    f0_batch_in = f0_batch_in.contiguous()
                f0_all = model.f0_predictor(f0_batch_in.double(), finalize=finalize).to(f0_batch_in)
            f0_new = f0_all[:, f0_slice_ref:]
            if f0_new.shape != (batch_size, f0_delta_ref):
                raise RuntimeError(f"Unexpected batched causal f0 shape {tuple(f0_new.shape)}")

            cycles, new_sources = _synthesize_batched_harmonic_source(
                model,
                f0_new,
                caches,
                [row_meta[2] for row_meta in meta],
                hop=hop,
            )
            next_phases = cycles[:, -1:].remainder(1).clone()

            src_hist_batch = _stack_or_view_dim0([cache["source"] for cache in caches])
            full_srcs = torch.cat((src_hist_batch, new_sources), dim=2)
            dec_features = full_mels[:, :, dec_mel_start:dec_mel_end]
            dec_sources = full_srcs[:, :, dec_src_start:]
            if isinstance(model.decode, _CausalHiFTDecodeGraphWrapper):
                batched_speech = model.decode.decode_sliced(
                    dec_features,
                    dec_sources,
                    finalize=finalize,
                    emit_start=dec_emit_ref * hop,
                )
            else:
                if not dec_features.is_contiguous():
                    dec_features = dec_features.contiguous()
                if not dec_sources.is_contiguous():
                    dec_sources = dec_sources.contiguous()
                batched_speech = model.decode(dec_features, dec_sources, finalize=finalize)
                batched_speech = batched_speech[:, dec_emit_ref * hop :]
            expected_samples = speech_delta_ref * hop
            if batched_speech.shape != (batch_size, expected_samples):
                raise RuntimeError(
                    f"HiFT returned {tuple(batched_speech.shape)}, expected {(batch_size, expected_samples)}"
                )

        # Materialize one owned batch buffer per kept cache tensor and slice sibling views.
        kept_mels = full_mels[:, :, keep_mel_rel:].clone()
        kept_srcs = full_srcs[:, :, keep_src_rel:].clone()
        # Run _observe() and uniform batch postprocessing BEFORE mutating caches so any
        # exception leaves caller caches untouched without cloning 7*B scalar tensors.
        observe = getattr(bounded_vocoder, "_observe", None)
        if callable(observe):
            observe(
                mel_buffer_frames=int(full_mels.shape[-1]) if mels is not None else 0,
                source_buffer_frames=int(full_srcs.shape[-1]) // hop,
                f0_input_frames=f0_in_len,
                cumsum_frames=f0_delta_ref,
                decoder_input_frames=dec_in_len,
                mel_cache_frames=int(kept_mels.shape[-1]),
                source_cache_frames=int(kept_srcs.shape[-1]) // hop,
            )
        batch_post_done = False
        clear_first_flags = False
        advance_gate_pos = False
        if apply_postprocess and expected_samples > 0:
            first_flags = [row_meta[8] for row_meta in meta]
            all_first = all(first_flags)
            none_first = not any(first_flags)
            if all_first or none_first:
                gate_positions: list[int] | None = None
                if prefix_wave_notch is not None and all("gate_pos" in cache for cache in caches):
                    gate_positions = [int(cache["gate_pos"].item()) for cache in caches]
                uniform_gate = gate_positions is None or len(set(gate_positions)) == 1
                if uniform_gate:
                    batch_fresh = False
                    if all_first:
                        clear_first_flags = True
                        if not finalize:
                            silence = batched_speech.new_zeros(batch_size, source_cache_len)
                            batched_speech = torch.cat([silence, batched_speech], dim=1)
                            batch_fresh = True
                    if gate_positions is not None and prefix_wave_notch is not None:
                        before = gate_positions[0]
                        advance_gate_pos = True
                        centre_frames, half_frames = (float(v) for v in prefix_wave_notch)
                        centre = centre_frames * hop_samples
                        half = half_frames * hop_samples
                        if half > 0 and before < centre + half and before + expected_samples > centre - half:
                            gain = _get_prefix_wave_notch_gain(
                                batched_speech.device,
                                batched_speech.dtype,
                                before,
                                expected_samples,
                                centre,
                                half,
                            )
                            if not batch_fresh:
                                batched_speech = batched_speech.clone()
                            n_tot = int(batched_speech.shape[-1])
                            batched_speech[:, n_tot - expected_samples :].mul_(gain)
                    batch_post_done = True

        need_stage = not _already_staged and apply_postprocess and not batch_post_done
        staged = [_copy_vocoder_cache(cache) for cache in caches] if need_stage else caches
        outputs: list[torch.Tensor] = []
        for idx, (cache, row_meta) in enumerate(zip(staged, meta, strict=True)):
            _, _, _, _, _, new_source_end, new_emitted, _, was_first = row_meta
            keep_mel = max(0, min(new_emitted - history, new_source_end - f0_left))
            keep_source = max(0, new_emitted - history)
            cache["mel"] = kept_mels[idx : idx + 1]
            cache["source"] = kept_srcs[idx : idx + 1]
            cache["phase"] = next_phases[idx : idx + 1]
            cache["mel_offset"].fill_(keep_mel)
            cache["source_offset"].fill_(keep_source)
            cache["source_end"].fill_(new_source_end)
            cache["speech_offset"].fill_(new_emitted * hop)
            if finalize:
                cache["finalized"].fill_(1)
            if clear_first_flags:
                cache["first_chunk"].zero_()
            if advance_gate_pos:
                cache["gate_pos"] += expected_samples

            speech_row = batched_speech[idx : idx + 1]
            if apply_postprocess and not batch_post_done:
                speech_row = _apply_vocode_postprocess(
                    speech_row,
                    cache,
                    last_chunk=finalize,
                    was_first=was_first,
                    source_cache_len=source_cache_len,
                    hop_samples=hop_samples,
                    prefix_wave_notch=prefix_wave_notch,
                )
            outputs.append(speech_row)
        if need_stage:
            for cache, update in zip(caches, staged, strict=True):
                cache.update(update)
        return outputs

    # 1. Append fresh mel (when provided) and gather batched f0 inputs.
    appended_mels: list[torch.Tensor] = []
    f0_inputs: list[torch.Tensor] = []
    for idx, (cache, row_meta) in enumerate(zip(caches, meta, strict=True)):
        mel_offset, _, _, _, f0_start, _, _, _, _ = row_meta
        if mels is not None:
            full_mel = torch.cat((cache["mel"], mels[idx].float()), dim=2)
        else:
            full_mel = cache["mel"]
        appended_mels.append(full_mel)
        f0_inputs.append(full_mel[:, :, f0_start - mel_offset :])

    with torch.amp.autocast(ref_dev.type, enabled=False):
        f0_batch_in = torch.cat(f0_inputs, dim=0)
        raw_f0 = getattr(model.f0_predictor, "_raw_fp32_f0_predictor", None) or getattr(
            model, "_raw_fp32_f0_predictor", None
        )
        if raw_f0 is not None:
            f0_all = raw_f0(f0_batch_in.float(), finalize=finalize).to(f0_batch_in)
        else:
            f0_all = model.f0_predictor(f0_batch_in.double(), finalize=finalize).to(f0_batch_in)
        f0_new = f0_all[:, f0_slice_ref:]
        if f0_new.shape != (batch_size, f0_delta_ref):
            raise RuntimeError(f"Unexpected batched causal f0 shape {tuple(f0_new.shape)}")

        # 2. Vectorized batched causal harmonic source synthesis (FP64 phase accumulation).
        cycles, new_sources = _synthesize_batched_harmonic_source(
            model,
            f0_new,
            caches,
            [row_meta[2] for row_meta in meta],
            hop=hop,
        )
        next_phases = cycles[:, -1:].remainder(1).clone()

        # 3. Gather batched decoder features & source, replay ONE batched CUDA Graph!
        dec_features_list: list[torch.Tensor] = []
        dec_sources_list: list[torch.Tensor] = []
        full_sources: list[torch.Tensor] = []
        for idx, (full_mel, cache, row_meta) in enumerate(zip(appended_mels, caches, meta, strict=True)):
            mel_offset, source_offset, _, _, _, new_source_end, _, dec_start, _ = row_meta
            full_src = torch.cat((cache["source"], new_sources[idx : idx + 1]), dim=2)
            full_sources.append(full_src)
            dec_features_list.append(full_mel[:, :, dec_start - mel_offset : new_source_end - mel_offset])
            dec_sources_list.append(full_src[:, :, (dec_start - source_offset) * hop :])

        dec_features = torch.cat(dec_features_list, dim=0)
        dec_sources = torch.cat(dec_sources_list, dim=0)
        if isinstance(model.decode, _CausalHiFTDecodeGraphWrapper):
            batched_speech = model.decode.decode_sliced(
                dec_features,
                dec_sources,
                finalize=finalize,
                emit_start=dec_emit_ref * hop,
            )
        else:
            batched_speech = model.decode(dec_features, dec_sources, finalize=finalize)
            batched_speech = batched_speech[:, dec_emit_ref * hop :]
        expected_samples = speech_delta_ref * hop
        if batched_speech.shape != (batch_size, expected_samples):
            raise RuntimeError(
                f"HiFT returned {tuple(batched_speech.shape)}, expected {(batch_size, expected_samples)}"
            )

    # 4. Update each row's bounded cache and optionally run onset/notch postprocessing.
    staged = caches if _already_staged else [_copy_vocoder_cache(cache) for cache in caches]
    outputs: list[torch.Tensor] = []
    for idx, (full_mel, full_src, cache, row_meta) in enumerate(
        zip(appended_mels, full_sources, staged, meta, strict=True)
    ):
        mel_offset, source_offset, _, _, _, new_source_end, new_emitted, _, was_first = row_meta
        keep_mel = max(0, min(new_emitted - history, new_source_end - f0_left))
        keep_source = max(0, new_emitted - history)
        cache["mel"] = full_mel[:, :, keep_mel - mel_offset :].clone()
        cache["source"] = full_src[:, :, (keep_source - source_offset) * hop :].clone()
        cache["phase"] = next_phases[idx : idx + 1].clone()
        cache["mel_offset"].fill_(keep_mel)
        cache["source_offset"].fill_(keep_source)
        cache["source_end"].fill_(new_source_end)
        cache["speech_offset"].fill_(new_emitted * hop)
        if finalize:
            cache["finalized"].fill_(1)

        speech_row = batched_speech[idx : idx + 1]
        if apply_postprocess:
            speech_row = _apply_vocode_postprocess(
                speech_row,
                cache,
                last_chunk=finalize,
                was_first=was_first,
                source_cache_len=source_cache_len,
                hop_samples=hop_samples,
                prefix_wave_notch=prefix_wave_notch,
            )
        outputs.append(speech_row)
    observe = getattr(bounded_vocoder, "_observe", None)
    if callable(observe):
        # BoundedVocoder checks per-row limits and records the largest window seen.
        observe(
            mel_buffer_frames=max(m.shape[-1] for m in appended_mels) if mels is not None else 0,
            source_buffer_frames=max(s.shape[-1] for s in full_sources) // hop,
            f0_input_frames=f0_in_len,
            cumsum_frames=f0_delta_ref,
            decoder_input_frames=dec_in_len,
            mel_cache_frames=max(c["mel"].shape[-1] for c in staged),
            source_cache_frames=max(c["source"].shape[-1] for c in staged) // hop,
        )
    if not _already_staged:
        for cache, update in zip(caches, staged, strict=True):
            cache.update(update)
    return outputs


@torch.inference_mode()
def _batched_vocode_nonfinal(
    bounded_vocoder: Any,
    mels: list[torch.Tensor],
    caches: list[dict[str, torch.Tensor]],
    *,
    source_cache_len: int,
    hop_samples: int,
    prefix_wave_notch: tuple[float, float] | None,
) -> list[torch.Tensor] | None:
    """Batch compatible non-final rows, falling back to serial on a geometry miss."""
    if len({m.shape[-1] for m in mels}) > 1:
        return _batched_vocode_step1_padded(
            bounded_vocoder,
            mels,
            caches,
            apply_postprocess=True,
            source_cache_len=source_cache_len,
            hop_samples=hop_samples,
            prefix_wave_notch=prefix_wave_notch,
        )
    return _batched_vocode_process_group(
        bounded_vocoder,
        mels,
        caches,
        finalize=False,
        apply_postprocess=True,
        source_cache_len=source_cache_len,
        hop_samples=hop_samples,
        prefix_wave_notch=prefix_wave_notch,
    )


def _can_copy_vocoder(bv: Any) -> bool:
    """Only rebind the known instance method when isolating serial rows."""
    return (
        callable(getattr(bv, "_process", None))
        and hasattr(bv, "__dict__")
        and "_process" not in vars(bv)
        and "stream" not in vars(bv)
        and ("_source" not in vars(bv) or getattr(bv._source, "__func__", None) is _fast_bv_source)
    )


def _supports_two_step_final(bv: Any) -> bool:
    """Keep warmup and live dispatch on the same terminal path."""
    model = getattr(bv, "model", None)
    source = getattr(model, "m_source", None)
    return (
        _can_copy_vocoder(bv)
        and callable(getattr(model, "f0_predictor", None))
        and callable(getattr(model, "decode", None))
        and hasattr(source, "l_sin_gen")
        and hasattr(source, "l_linear")
        and hasattr(source, "l_tanh")
    )


def _vocode_step1_prefix_key(
    bounded_vocoder: Any,
    cache: dict[str, torch.Tensor],
) -> tuple[int, int, int, int, int, int] | None:
    """Return the relative prefix-cache geometry key for right-padded Step 1 batching."""
    if bool(cache["finalized"].item()):
        return None
    hop = bounded_vocoder.hop
    mel_offset = int(cache["mel_offset"].item())
    source_offset = int(cache["source_offset"].item())
    source_end = int(cache["source_end"].item())
    emitted, remainder = divmod(int(cache["speech_offset"].item()), hop)
    f0_start = max(0, source_end - bounded_vocoder.f0_left)
    dec_start = max(0, emitted - bounded_vocoder.history)
    if (
        remainder
        or mel_offset > min(f0_start, dec_start)
        or source_offset > dec_start
        or cache["source"].shape != (1, 1, (source_end - source_offset) * hop)
    ):
        return None
    return (
        int(cache["mel"].shape[-1]),
        int(cache["source"].shape[-1]),
        source_end - mel_offset,
        emitted - mel_offset,
        f0_start - mel_offset,
        dec_start - source_offset,
    )


@torch.inference_mode()
def _batched_vocode_step1_padded(
    bounded_vocoder: Any,
    mels: list[torch.Tensor],
    caches: list[dict[str, torch.Tensor]],
    *,
    apply_postprocess: bool = False,
    source_cache_len: int = 0,
    hop_samples: int = 480,
    prefix_wave_notch: tuple[float, float] | None = None,
    _already_staged: bool = False,
) -> list[torch.Tensor] | None:
    """Batch heterogeneous Step 1 (``finalize=False``) rows via causal right-padding.

    Because ``f0_predictor(finalize=False)`` and ``decode(finalize=False)`` enforce
    strict causal right-context ``f0_right`` / ``decoder_right``, right-padding shorter
    rows up to ``pad_w = max(W_i)`` does not affect any valid frame ``< true_avail_sp_i``.
    After one batched GPU pass, each row slices its exact valid waveform and updates its
    cache back to its exact unpadded ``W_i`` state so Step 2 (``finalize=True``) matches
    serial execution. Custom decoders must explicitly guarantee this right context.
    """
    batch_size = len(caches)
    if (
        batch_size <= 1
        or len(mels) != batch_size
        or getattr(bounded_vocoder, "_supports_step1_padding", False) is not True
    ):
        return None
    hop = bounded_vocoder.hop
    f0_left = bounded_vocoder.f0_left
    f0_right = bounded_vocoder.f0_right
    history = bounded_vocoder.history
    decoder_right = bounded_vocoder.decoder_right
    model = bounded_vocoder.model
    if f0_right < 0 or decoder_right < 0:
        return None
    if not (hasattr(model, "f0_predictor") and hasattr(model, "m_source") and hasattr(model, "decode")):
        return None

    ref_dev = mels[0].device
    widths: list[int] = []
    prefix_ref: tuple[int, int, int, int, int, int] | None = None
    for mel, cache in zip(mels, caches, strict=True):
        if (
            mel.ndim != 3
            or mel.shape[:2] != (1, model.conv_pre.in_channels)
            or mel.device != ref_dev
            or cache["mel"].ndim != 3
            or cache["mel"].shape[:2] != mel.shape[:2]
            or cache["mel"].device != ref_dev
            or cache["mel"].dtype != torch.float32
            or cache["source"].device != ref_dev
            or cache["source"].dtype != torch.float32
            or cache["phase"].device != ref_dev
            or cache["phase"].dtype != torch.float64
            or cache["phase"].shape != (1, 1, model.nb_harmonics + 1)
        ):
            return None
        w = int(mel.shape[2])
        if _vocode_process_shape(bounded_vocoder, cache, w, finalize=False) is None:
            return None
        pkey = _vocode_step1_prefix_key(bounded_vocoder, cache)
        if pkey is None:
            return None
        if prefix_ref is None:
            prefix_ref = pkey
        elif pkey != prefix_ref:
            return None
        widths.append(w)

    pad_w = max(widths)
    pad_shape = _vocode_process_shape(bounded_vocoder, caches[0], pad_w, finalize=False)
    if pad_shape is None:
        return None
    pad_f0_in_len, pad_f0_delta, pad_f0_slice, pad_dec_in_len, pad_dec_emit, pad_sp_delta = pad_shape

    meta: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
    for w, cache in zip(widths, caches, strict=True):
        mel_offset = int(cache["mel_offset"].item())
        source_offset = int(cache["source_offset"].item())
        source_end = int(cache["source_end"].item())
        emitted = int(cache["speech_offset"].item()) // hop
        mel_hist = int(cache["mel"].shape[-1])
        true_received = mel_offset + mel_hist + w
        true_src_end = max(0, true_received - f0_right)
        true_f0_delta = true_src_end - source_end
        true_avail_sp = max(0, true_src_end - decoder_right)
        true_sp_delta = true_avail_sp - emitted
        f0_start = max(0, source_end - f0_left)
        dec_start = max(0, emitted - history)
        if true_f0_delta <= 0 or true_f0_delta > pad_f0_delta or true_sp_delta <= 0 or true_sp_delta > pad_sp_delta:
            return None
        meta.append(
            (
                mel_offset,
                source_offset,
                source_end,
                emitted,
                f0_start,
                dec_start,
                true_src_end,
                true_f0_delta,
                true_avail_sp,
                true_sp_delta,
            )
        )

    # All rows share identical relative prefix geometry (verified by prefix_ref),
    # so materialize batched mel/source prefixes in 2 GPU cats instead of 2*B+3.
    mel_ch = int(mels[0].shape[1])
    mel_hist0, src_hist0, src_end_rel0, _, f0_rel0, dec_src_rel0 = prefix_ref
    dec_mel_rel0 = dec_src_rel0 + src_end_rel0 - (src_hist0 // hop)
    pad_src_end_rel = src_end_rel0 + pad_f0_delta
    if all(w == pad_w for w in widths):
        batched_mel = torch.cat([m.float() for m in mels], dim=0)
    else:
        batched_mel = mels[0].new_zeros((batch_size, mel_ch, pad_w), dtype=torch.float32)
        for idx, (mel, w) in enumerate(zip(mels, widths, strict=True)):
            if w > 0:
                batched_mel[idx, :, :w].copy_(mel[0])
    if mel_hist0 > 0:
        batched_mel_hist = torch.cat([c["mel"] for c in caches], dim=0)
        full_mels = torch.cat((batched_mel_hist, batched_mel), dim=2)
    else:
        full_mels = batched_mel

    with torch.amp.autocast(ref_dev.type, enabled=False):
        f0_batch_in = full_mels[:, :, f0_rel0:]
        raw_f0 = getattr(model.f0_predictor, "_raw_fp32_f0_predictor", None) or getattr(
            model, "_raw_fp32_f0_predictor", None
        )
        if raw_f0 is not None:
            f0_all = raw_f0(f0_batch_in.float(), finalize=False).to(f0_batch_in)
        else:
            f0_all = model.f0_predictor(f0_batch_in.double(), finalize=False).to(f0_batch_in)
        f0_new = f0_all[:, pad_f0_slice:]
        if f0_new.shape != (batch_size, pad_f0_delta):
            raise RuntimeError(f"Unexpected padded Step 1 f0 shape {tuple(f0_new.shape)}")

        cycles, new_sources = _synthesize_batched_harmonic_source(
            model,
            f0_new,
            caches,
            [row_meta[2] for row_meta in meta],
            hop=hop,
        )

        if src_hist0 > 0:
            batched_src_hist = torch.cat([c["source"] for c in caches], dim=0)
            full_sources = torch.cat((batched_src_hist, new_sources), dim=2)
        else:
            full_sources = new_sources
        dec_features = full_mels[:, :, dec_mel_rel0:pad_src_end_rel]
        dec_sources = full_sources[:, :, dec_src_rel0 * hop :]
        if isinstance(model.decode, _CausalHiFTDecodeGraphWrapper):
            batched_speech = model.decode.decode_sliced(
                dec_features,
                dec_sources,
                finalize=False,
                emit_start=pad_dec_emit * hop,
            )
        else:
            batched_speech = model.decode(dec_features, dec_sources, finalize=False)
            batched_speech = batched_speech[:, pad_dec_emit * hop :]
        if batched_speech.shape != (batch_size, pad_sp_delta * hop):
            expected_shape = (batch_size, pad_sp_delta * hop)
            raise RuntimeError(f"Padded Step 1 HiFT returned {tuple(batched_speech.shape)}, expected {expected_shape}")

    staged = caches if _already_staged else [_copy_vocoder_cache(cache) for cache in caches]
    batch_s1_post_done = False
    s1_prepend_len = 0
    s1_clear_first = False
    if apply_postprocess and pad_sp_delta > 0:
        first_flags = [bool(cache["first_chunk"].item()) for cache in staged]
        all_first = all(first_flags)
        none_first = not any(first_flags)
        if all_first or none_first:
            has_gates = prefix_wave_notch is not None and all("gate_pos" in cache for cache in staged)
            gate_positions = [int(cache["gate_pos"].item()) for cache in staged] if has_gates else None
            if gate_positions is None or len(set(gate_positions)) == 1:
                pad_samples = pad_sp_delta * hop
                if gate_positions is not None and prefix_wave_notch is not None:
                    before = gate_positions[0]
                    centre_frames, half_frames = (float(v) for v in prefix_wave_notch)
                    centre = centre_frames * hop_samples
                    half = half_frames * hop_samples
                    if half > 0 and before < centre + half and before + pad_samples > centre - half:
                        gain_pad = _get_prefix_wave_notch_gain(
                            batched_speech.device,
                            batched_speech.dtype,
                            before,
                            pad_samples,
                            centre,
                            half,
                        )
                        batched_speech = batched_speech * gain_pad
                if all_first:
                    if source_cache_len > 0:
                        silence = batched_speech.new_zeros(batch_size, source_cache_len)
                        batched_speech = torch.cat([silence, batched_speech], dim=1)
                        s1_prepend_len = source_cache_len
                    s1_clear_first = True
                batch_s1_post_done = True

    # Vectorize per-row cache writeback (phase + bucketed mel/source clones)
    # so C=32 does ~3 GPU launches instead of 3*B=96 per-row clones.
    def _stage_s1_idx(vals: list[int], dev: torch.device) -> torch.Tensor:
        if dev.type == "cuda" and torch.version.hip is None and not torch.cuda.is_current_stream_capturing():
            stager = getattr(model, "_s1_cache_idx_stager", None)
            if not isinstance(stager, DeviceStager):
                stager = DeviceStager(dtype=torch.int64, slots=32, group=8, capacity=256)
                try:
                    model._s1_cache_idx_stager = stager
                except AttributeError:
                    pass
            return stager(vals, dev)
        return index_to_device(vals, dev, dtype=torch.long)

    f0_deltas = [row_meta[7] for row_meta in meta]
    if len(set(f0_deltas)) == 1:
        d0 = f0_deltas[0]
        next_phases = cycles[:, d0 - 1 : d0].remainder(1).clone()
    else:
        idx_all = _stage_s1_idx(list(range(batch_size)) + [d - 1 for d in f0_deltas], cycles.device)
        next_phases = cycles[idx_all[:batch_size], idx_all[batch_size:]].unsqueeze(1).remainder(1).clone()

    mel_slices: list[tuple[int, int, int, int]] = []
    src_slices: list[tuple[int, int, int, int]] = []
    mel_buckets: dict[tuple[int, int], list[int]] = {}
    src_buckets: dict[tuple[int, int], list[int]] = {}
    for idx, (w, row_meta) in enumerate(zip(widths, meta, strict=True)):
        mel_offset, source_offset, _, _, _, _, true_src_end, true_f0_delta, true_avail_sp, _ = row_meta
        true_mel_len = mel_hist0 + w
        true_src_len = src_hist0 + true_f0_delta * hop
        keep_mel = max(0, min(true_avail_sp - history, true_src_end - f0_left))
        keep_source = max(0, true_avail_sp - history)
        mel_rel_start = keep_mel - mel_offset
        src_rel_start = (keep_source - source_offset) * hop
        mel_slices.append((keep_mel, mel_rel_start, true_mel_len, true_mel_len))
        src_slices.append((keep_source, src_rel_start, true_src_len, true_src_len // hop))
        mel_buckets.setdefault((mel_rel_start, true_mel_len), []).append(idx)
        src_buckets.setdefault((src_rel_start, true_src_len), []).append(idx)

    kept_mel_views: list[torch.Tensor | None] = [None] * batch_size
    for (s_rel, e_rel), grp in mel_buckets.items():
        if len(grp) == batch_size:
            buf = full_mels[:, :, s_rel:e_rel].clone()
            for i in range(batch_size):
                kept_mel_views[i] = buf[i : i + 1]
        elif len(grp) >= 2:
            buf = full_mels.index_select(0, _stage_s1_idx(grp, full_mels.device))[:, :, s_rel:e_rel].clone()
            for pos, i in enumerate(grp):
                kept_mel_views[i] = buf[pos : pos + 1]
        else:
            i0 = grp[0]
            kept_mel_views[i0] = full_mels[i0 : i0 + 1, :, s_rel:e_rel].clone()

    kept_src_views: list[torch.Tensor | None] = [None] * batch_size
    for (s_rel, e_rel), grp in src_buckets.items():
        if len(grp) == batch_size:
            buf = full_sources[:, :, s_rel:e_rel].clone()
            for i in range(batch_size):
                kept_src_views[i] = buf[i : i + 1]
        elif len(grp) >= 2:
            buf = full_sources.index_select(0, _stage_s1_idx(grp, full_sources.device))[:, :, s_rel:e_rel].clone()
            for pos, i in enumerate(grp):
                kept_src_views[i] = buf[pos : pos + 1]
        else:
            i0 = grp[0]
            kept_src_views[i0] = full_sources[i0 : i0 + 1, :, s_rel:e_rel].clone()

    outputs: list[torch.Tensor] = []
    max_mel_buf = 0
    max_src_buf = 0
    for idx, (cache, row_meta) in enumerate(zip(staged, meta, strict=True)):
        _, _, _, _, _, _, true_src_end, _, true_avail_sp, true_sp_delta = row_meta
        keep_mel, _, _, true_mel_len = mel_slices[idx]
        keep_source, _, _, true_src_frames = src_slices[idx]
        max_mel_buf = max(max_mel_buf, true_mel_len)
        max_src_buf = max(max_src_buf, true_src_frames)
        kept_mel = kept_mel_views[idx]
        kept_src = kept_src_views[idx]
        assert kept_mel is not None and kept_src is not None
        cache["mel"] = kept_mel
        cache["source"] = kept_src
        cache["phase"] = next_phases[idx : idx + 1]
        cache["mel_offset"].fill_(keep_mel)
        cache["source_offset"].fill_(keep_source)
        cache["source_end"].fill_(true_src_end)
        cache["speech_offset"].fill_(true_avail_sp * hop)
        row_samples = true_sp_delta * hop
        if batch_s1_post_done:
            if s1_clear_first:
                cache["first_chunk"].zero_()
            if prefix_wave_notch is not None and "gate_pos" in cache:
                cache["gate_pos"] += row_samples
            speech = batched_speech[idx : idx + 1, : s1_prepend_len + row_samples]
        else:
            speech = batched_speech[idx : idx + 1, :row_samples]
            if apply_postprocess:
                # Postprocess staged counters too. A later row can still fail.
                speech = _apply_vocode_postprocess(
                    speech,
                    cache,
                    last_chunk=False,
                    was_first=bool(cache["first_chunk"].item()),
                    source_cache_len=source_cache_len,
                    hop_samples=hop_samples,
                    prefix_wave_notch=prefix_wave_notch,
                )
        outputs.append(speech)

    observe = getattr(bounded_vocoder, "_observe", None)
    if callable(observe):
        observe(
            mel_buffer_frames=max_mel_buf,
            source_buffer_frames=max_src_buf,
            f0_input_frames=pad_f0_in_len,
            cumsum_frames=pad_f0_delta,
            decoder_input_frames=pad_dec_in_len,
            mel_cache_frames=max(c["mel"].shape[-1] for c in staged),
            source_cache_frames=max(c["source"].shape[-1] for c in staged) // hop,
        )
    if not _already_staged:
        for cache, update in zip(caches, staged, strict=True):
            cache.update(update)
    return outputs


@torch.inference_mode()
def _batched_vocode_final_two_step(
    bounded_vocoder: Any,
    mels: list[torch.Tensor],
    caches: list[dict[str, torch.Tensor]],
    *,
    source_cache_len: int,
    hop_samples: int,
    prefix_wave_notch: tuple[float, float] | None,
    max_batch: int = 16,
) -> list[torch.Tensor]:
    """Run both passes on validated rows. Publish caches only after all postprocessing succeeds."""
    staged = [_copy_vocoder_cache(cache) for cache in caches]
    parts: list[list[torch.Tensor]] = [[] for _ in mels]
    chunk_cap = max(1, int(max_batch))
    bv = copy(bounded_vocoder)
    observe = getattr(bv, "_observe", None)
    track_maxima = callable(observe) and isinstance(getattr(bv, "maxima", None), dict)
    if track_maxima:
        bv.maxima = bv.maxima.copy()
    if getattr(getattr(bv, "_source", None), "__func__", None) is _fast_bv_source:
        bv._source = _fast_bv_source.__get__(bv)
    try:
        for finalize in (False, True):
            groups: dict[tuple[int, ...], list[int]] = {}
            serial: list[int] = []
            for i, cache in enumerate(staged):
                frames = 0 if finalize else int(mels[i].shape[2])
                if not finalize and not frames:
                    continue
                shape = _vocode_process_shape(bv, cache, frames, finalize=finalize)
                if shape is None:
                    serial.append(i)
                else:
                    groups.setdefault(shape, []).append(i)

            merge_widths = (
                not finalize
                and chunk_cap > 1
                and len(groups) >= 2
                and getattr(bv, "_supports_step1_padding", False) is True
            )
            if merge_widths:
                prefix_buckets: dict[tuple[int, ...], list[int]] = {}
                for idxs in groups.values():
                    for i in idxs:
                        pkey = _vocode_step1_prefix_key(bv, staged[i])
                        if pkey is None:
                            serial.append(i)
                        else:
                            prefix_buckets.setdefault(pkey, []).append(i)
                groups = prefix_buckets

            for idxs in groups.values():
                if merge_widths:
                    idxs.sort(key=lambda i: int(mels[i].shape[2]), reverse=True)
                for start in range(0, len(idxs), chunk_cap):
                    sub = idxs[start : start + chunk_cap]
                    if len(sub) == 1:
                        serial.extend(sub)
                        continue
                    sub_caches = [staged[i] for i in sub]
                    if merge_widths and mels[sub[0]].shape[2] != mels[sub[-1]].shape[2]:
                        result = _batched_vocode_step1_padded(
                            bv, [mels[i] for i in sub], sub_caches, _already_staged=True
                        )
                    else:
                        result = _batched_vocode_process_group(
                            bv,
                            None if finalize else [mels[i] for i in sub],
                            sub_caches,
                            finalize=finalize,
                            apply_postprocess=False,
                            _already_staged=True,
                        )
                    if result is None:
                        serial.extend(sub)
                        continue
                    for i, speech in zip(sub, result, strict=True):
                        parts[i].append(speech)

            with torch.amp.autocast(mels[0].device.type, enabled=False):
                for i in serial:
                    bv.cache = staged[i]
                    if not finalize:
                        bv.cache["mel"] = torch.cat((bv.cache["mel"], mels[i].float()), dim=2)
                        if callable(observe):
                            observe(mel_buffer_frames=bv.cache["mel"].shape[-1])
                    speech = bv._process(finalize)
                    if finalize:
                        bv.cache["finalized"].fill_(1)
                    if speech.shape[-1]:
                        parts[i].append(speech)
    finally:
        # A bound _source would otherwise retain the last row's GPU cache until cyclic GC.
        vars(bv).pop("_source", None)

    outputs = []
    for pieces, cache, original in zip(parts, staged, caches, strict=True):
        if not pieces:
            speech = cache["mel"].new_zeros(1, 0)
        else:
            speech = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)
        outputs.append(
            _apply_vocode_postprocess(
                speech,
                cache,
                last_chunk=True,
                was_first=bool(original["first_chunk"].item()),
                source_cache_len=source_cache_len,
                hop_samples=hop_samples,
                prefix_wave_notch=prefix_wave_notch,
            )
        )
    if track_maxima:
        bounded_vocoder._observe(**bv.maxima)
    for cache, update in zip(caches, staged, strict=True):
        cache.update(update)
    return outputs


@torch.inference_mode()
def _batched_vocode_final(
    bounded_vocoder: Any,
    mels: list[torch.Tensor],
    caches: list[dict[str, torch.Tensor]],
    *,
    source_cache_len: int,
    hop_samples: int,
    prefix_wave_notch: tuple[float, float] | None,
    max_batch: int = 16,
) -> list[torch.Tensor] | None:
    """Finalize a group atomically on CUDA using 2-step true batching or multi-lane fallback.

    ``BoundedVocoder.stream(mel, finalize=True)`` runs a non-final ``_process(False)``
    pass on any non-empty fresh mel followed by a ``_process(True)`` tail flush whose
    post-step-1 cache shape is identical across all steady rows regardless of chunk
    width. On CUDA with real ``CausalHiFTGenerator`` modules (``f0_predictor`` +
    ``m_source`` + ``decode``), running Step 1 grouped by relative shape and Step 2
    in single-stream batched ``B <= max_batch`` passes avoids MPS multi-stream
    serialization (~3x faster than 8-lane B=1 under MPS, LSD ~0.06 dB vs serial).
    Falls back to per-lane B=1 graphs or serial ``_vocode_single`` otherwise.
    """
    if len(caches) <= 1 or len(mels) != len(caches):
        return None
    for mel, cache in zip(mels, caches, strict=True):
        if mel.ndim != 3 or mel.shape[:2] != cache["mel"].shape[:2]:
            return None
        if mel.shape[2] > bounded_vocoder.block_frames or bool(cache["finalized"].item()):
            return None

    same_cuda_device = mels[0].is_cuda and all(m.device == mels[0].device for m in mels)
    if same_cuda_device and _supports_two_step_final(bounded_vocoder):
        with torch.accelerator.device_index(mels[0].device.index):
            return _batched_vocode_final_two_step(
                bounded_vocoder,
                mels,
                caches,
                source_cache_len=source_cache_len,
                hop_samples=hop_samples,
                prefix_wave_notch=prefix_wave_notch,
                max_batch=max_batch,
            )

    # Custom stream implementations may update histories and phase in place.
    staged = [{key: value.clone() for key, value in cache.items()} for cache in caches]
    model = getattr(bounded_vocoder, "model", None)
    decode_wrapper = getattr(model, "decode", None)
    lanes_info = (
        decode_wrapper.get_terminal_lanes(mels[0].device)
        if (
            isinstance(decode_wrapper, _CausalHiFTDecodeGraphWrapper)
            and same_cuda_device
            and _can_copy_vocoder(bounded_vocoder)
        )
        else None
    )
    if lanes_info is None:
        outputs = [
            _vocode_single(
                bounded_vocoder,
                mel,
                cache,
                last_chunk=True,
                source_cache_len=source_cache_len,
                hop_samples=hop_samples,
                prefix_wave_notch=prefix_wave_notch,
            )
            for mel, cache in zip(mels, staged, strict=True)
        ]
        for cache, update in zip(caches, staged, strict=True):
            cache.update(update)
        return outputs

    lanes, streams = lanes_info
    n_lanes = len(lanes)
    dev = mels[0].device
    raw_decode = decode_wrapper._decode_fn
    row_was_first = [bool(cache["first_chunk"].item()) for cache in staged]
    row_parts: list[list[torch.Tensor]] = []
    used_lanes: set[int] = set()
    next_lane = 0

    # A nested call must see the original decoder, process method and cache. Only
    # the per-call objects override dispatch. Parameters and graph pools stay shared.
    bv = copy(bounded_vocoder)
    bv.model = copy(model)
    orig_process = bv._process
    with torch.accelerator.device_index(dev.index):
        cur_s = torch.cuda.current_stream(dev)

        def _dispatch_decode(x: torch.Tensor, s: torch.Tensor | None = None, finalize: bool = False) -> torch.Tensor:
            nonlocal next_lane
            if s is None:
                s = x.new_zeros((x.shape[0], 1, 0))
            key = (
                tuple(x.shape),
                tuple(s.shape),
                x.dtype,
                s.dtype,
                bool(finalize),
                x.device.index,
                _cuda_precision_amp_key(),
            )
            li = next_lane
            entry = lanes[li]._graphs.get(key) if x.device == dev and s.device == dev else None
            if entry is None:
                return raw_decode(x, s, finalize=finalize)
            next_lane = (li + 1) % n_lanes
            graph, static_x, static_s, static_out, _retained = entry
            lane_stream = streams[li]
            used_lanes.add(li)
            lane_stream.wait_stream(cur_s)
            x.record_stream(lane_stream)
            s.record_stream(lane_stream)
            with torch.cuda.stream(lane_stream):
                static_x.copy_(x)
                static_s.copy_(s)
                graph.replay()
                out = static_out.clone()
                out.record_stream(cur_s)
            return out

        def _tracked_process(finalize: bool = False) -> torch.Tensor:
            # _process only slices the decoded tensor and checks its shape. Defer
            # stream()'s concatenation until the current stream has joined all lanes.
            part = orig_process(finalize=finalize)
            row_parts[-1].append(part)
            return part[:, :0]

        bv.model.decode = _dispatch_decode
        bv._process = _tracked_process
        decode_wrapper._terminal_active = True
        try:
            if getattr(getattr(bv, "_source", None), "__func__", None) is _fast_bv_source:
                bv._source = _fast_bv_source.__get__(bv)
            for mel, cache in zip(mels, staged, strict=True):
                row_parts.append([])
                bv.cache = cache
                bv.stream(mel, finalize=True)
        finally:
            try:
                for li in used_lanes:
                    cur_s.wait_stream(streams[li])
            finally:
                decode_wrapper._terminal_active = False
                del bv._process
                vars(bv).pop("_source", None)

        outputs: list[torch.Tensor] = []
        for idx, cache in enumerate(staged):
            pieces = row_parts[idx]
            if not pieces:
                speech = cache["mel"].new_zeros(1, 0)
            elif len(pieces) == 1:
                speech = pieces[0]
            else:
                speech = torch.cat(pieces, dim=1)
            outputs.append(
                _apply_vocode_postprocess(
                    speech,
                    cache,
                    last_chunk=True,
                    was_first=row_was_first[idx],
                    source_cache_len=source_cache_len,
                    hop_samples=hop_samples,
                    prefix_wave_notch=prefix_wave_notch,
                )
            )

    for cache, update in zip(caches, staged, strict=True):
        cache.update(update)
    return outputs


@dataclass
class _ActiveDecodeRow:
    item: _WorkItem
    prompt_key: tuple[str, str]
    features: Any
    flow_cache: dict[str, Any]
    hift_cache: dict[str, torch.Tensor]
    pending: list[int]
    flushed: bool
    mel_floor: int
    unit_frames: int = CODES_PER_SECOND
    partial_frames: int = 0
    early_first_pending: bool = False
    final_done: bool = False
    parts: list[torch.Tensor] | None = None

    def __post_init__(self) -> None:
        if self.parts is None:
            self.parts = []


class _PinnedH2DRing:
    """Reusable ring of pinned int64 host staging buffers synchronized by CUDA events.

    Eliminates per-step ``cudaHostAlloc`` / ``cudaFreeHost`` calls (which serialize
    CUDA work) while guaranteeing no host write overwrites an in-flight async H2D DMA.
    """

    def __init__(self, num_slots: int = 32) -> None:
        self._slots = [PinnedHostBuffer() for _ in range(max(1, num_slots))]
        self._cursor = 0

    def _acquire_slot(self, needed: int = 0) -> PinnedHostBuffer:
        slots = self._slots
        n = len(slots)
        start = self._cursor
        # Prefer an already-allocated free slot large enough to avoid live cudaHostAlloc.
        for offset in range(n):
            idx = (start + offset) % n
            slot = slots[idx]
            hbuf = slot._host
            done = slot._done
            if (
                hbuf is not None
                and hbuf.dtype == torch.long
                and hbuf.numel() >= needed
                and (done is None or done.query())
            ):
                self._cursor = (idx + 1) % n
                return slot
        for offset in range(n):
            idx = (start + offset) % n
            slot = slots[idx]
            done = slot._done
            if done is None or done.query():
                self._cursor = (idx + 1) % n
                return slot
        slot = slots[start]
        self._cursor = (start + 1) % n
        return slot

    def prewarm(self, device: torch.device, *, min_elements: int = 2048) -> None:
        """Pre-allocate all pinned slots at startup so live H2D copies never call cudaHostAlloc."""
        if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip is not None:
            return
        for slot in self._slots:
            with slot.stage((1,), torch.long, device, min_elements=min_elements):
                pass

    def copy_rows_to_device(
        self,
        rows_data: list[list[int]],
        device: torch.device,
        *,
        rows: int | None = None,
        cols: int | None = None,
        zero_pad: bool = False,
        dst: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Copy a rectangular batch, optionally padding short or missing rows with zeros."""
        height = len(rows_data) if rows is None else rows
        width = max(map(len, rows_data), default=0) if cols is None else cols
        if zero_pad:
            fits = height >= len(rows_data) and width >= 0 and all(len(row) <= width for row in rows_data)
        else:
            fits = height == len(rows_data) and width >= 0 and all(len(row) == width for row in rows_data)
        if not fits or (dst is not None and dst.shape != (height, width)):
            raise ValueError("Token rows do not match the requested staging shape")

        pinned = device.type == "cuda" and torch.cuda.is_available()
        if dst is not None:
            target = torch.cuda.current_stream(device).device if pinned and device.index is None else device
            if dst.device != target:
                raise ValueError("Token destination is on the wrong device")

        shape = (height, width)
        needed = height * width
        min_elements = max(needed, 2048)
        with ExitStack() as stack:
            if pinned:
                slot = self._acquire_slot(needed)
                try:
                    host = stack.enter_context(slot.stage(shape, torch.long, device, min_elements=min_elements))
                except torch.OutOfMemoryError:
                    pinned = False
            if zero_pad:
                if not pinned:
                    host = torch.empty(shape, dtype=torch.long, device="cpu")
                host_np = host.numpy()
                host_np.fill(0)
                for i, row in enumerate(rows_data):
                    if row:
                        host_np[i, : len(row)] = row
            else:
                if pinned:
                    if height > 0 and width > 0:
                        host.numpy()[...] = rows_data
                else:
                    host = torch.tensor(rows_data, dtype=torch.long, device="cpu").reshape(shape)
            return dst.copy_(host, non_blocking=pinned) if dst is not None else host.to(device, non_blocking=pinned)


def _get_h2d_ring(owner: Any) -> _PinnedH2DRing:
    """Create staging lazily, including for backends constructed without __init__."""
    ring = getattr(owner, "_minicpmo55_h2d_ring", None)
    if not isinstance(ring, _PinnedH2DRing):
        ring = _PinnedH2DRing()
        try:
            owner._minicpmo55_h2d_ring = ring
        except AttributeError:
            pass
    return ring


class _SharedTerminalFlowGraphs:
    """Masked padded FlowEncoder graphs (terminal + optional non-final) sharing one pool.

    Buckets are independent. Serialize replay and the output clone on the
    caller stream so no consumer holds pool storage across replays.
    """

    def __init__(
        self,
        body: Any,
        *,
        cnn: torch.Tensor,
        att: torch.Tensor,
        split: int,
        specs: list[tuple[int, int]],
        history: int,
        position_tables: Any,
        nonfinal_specs: list[tuple[int, int]] | None = None,
        lookahead: int = 3,
    ) -> None:
        device = att.device
        self.history = int(history)
        self.lookahead = int(lookahead)
        if self.history <= 0 or self.history % 2 or self.lookahead < 0:
            raise ValueError("Padded FlowEncoder requires even positive history and nonnegative lookahead")
        nonfinal_specs = nonfinal_specs or []
        self.split = int(split)
        self._position_tables = position_tables
        self._amp = (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        self._precision = _precision_state()
        all_specs = [*specs, *nonfinal_specs]
        max_rows = max(r for r, _ in all_specs)
        max_width = max(w for _, w in all_specs)
        with torch.inference_mode(False):
            self.tokens = torch.zeros((max_rows, max_width), device=device, dtype=torch.long)
            self.cnn = cnn.new_zeros((max_rows, *cnn.shape[1:]))
            self.low = att.new_zeros((self.split, max_rows, att.shape[2], self.history // 2, att.shape[4]))
            self.high = att.new_zeros((att.shape[0] - self.split, max_rows, att.shape[2], self.history, att.shape[4]))
            self.lengths = self.tokens.new_full((max_rows,), max_width)
            self.valid_lengths = self.tokens.new_full((max_rows,), max_width)
            self.offsets = self.tokens.new_zeros(max_rows)
        self._caller = torch.cuda.current_stream(device)
        self._stream = create_cuda_stream(device)
        self._pool = torch.cuda.graph_pool_handle()
        graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        nonfinal_graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, tuple[torch.Tensor, ...]]] = {}

        # Keep both kinds of capture atomic: an OOM retires the whole pool.
        ordered = [(r, w, True) for r, w in set(specs)]
        ordered += [(r, w, False) for r, w in set(nonfinal_specs) if w >= self.lookahead + 2]
        ordered.sort(key=lambda item: (item[0] * item[1], *item), reverse=True)
        self._stream.wait_stream(self._caller)
        try:
            with (
                torch.cuda.stream(self._stream),
                torch.autocast(self.tokens.device.type, enabled=self._amp[0], dtype=self._amp[1], cache_enabled=False),
            ):
                for rows, width, terminal in ordered:
                    lengths = self.lengths[:rows].fill_(width)
                    valid = lengths if terminal else self.valid_lengths[:rows].fill_(width - self.lookahead)
                    args = (
                        self.tokens[:rows, :width],
                        self.cnn[:rows],
                        self.low[:, :rows],
                        self.high[:, :rows],
                        lengths,
                        valid,
                        self.offsets[:rows].zero_(),
                    )
                    for _ in range(2):
                        body(*args, terminal_only=terminal)
                    if not graphs and not nonfinal_graphs:
                        self._held = tuple(position_tables())
                    graph = torch.cuda.CUDAGraph()
                    with pause_gc_during_capture(), torch.cuda.graph(graph, pool=self._pool, stream=self._stream):
                        outputs = body(*args, terminal_only=terminal)
                        if not terminal:
                            if not isinstance(outputs, tuple) or len(outputs) != 5:
                                raise RuntimeError("Unexpected non-final padded FlowEncoder output tuple")
                            # Conformer appends K/V without changing the prefix.
                            # Retain only the new frames so each bucket doesn't
                            # pin another full history in the shared pool.
                            outputs = (
                                *outputs[:3],
                                outputs[3][..., self.history // 2 :, :].clone(),
                                outputs[4][..., self.history :, :].clone(),
                            )
                    hidden = outputs if terminal else outputs[0]
                    if hidden.ndim != 3 or hidden.shape[:2] != (rows, 2 * width):
                        raise RuntimeError(f"Unexpected padded FlowEncoder output shape {tuple(hidden.shape)}")
                    if not self._same_position_tables():
                        raise RuntimeError("FlowEncoder position tables changed during capture")
                    if terminal:
                        graphs[(rows, width)] = (graph, hidden)
                    else:
                        nonfinal_graphs[(rows, width)] = (graph, outputs)
        finally:
            self._caller.wait_stream(self._stream)
        self.graphs = graphs
        self.nonfinal_graphs = nonfinal_graphs
        self._tokens_h2d_ring = _PinnedH2DRing()
        self._meta_h2d_ring = _PinnedH2DRing()
        self._tokens_h2d_ring.prewarm(self.tokens.device)
        self._meta_h2d_ring.prewarm(self.tokens.device)

    def _same_position_tables(self) -> bool:
        return tuple(map(id, self._position_tables())) == tuple(map(id, self._held))

    def compatible(self, device: torch.device) -> bool:
        return (
            device == self.tokens.device
            and not torch.is_grad_enabled()
            and torch.cuda.current_stream(device) == self._caller
            and self._amp == (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
            and self._precision == _precision_state()
            and not torch.cuda.is_current_stream_capturing()
            and self._same_position_tables()
        )

    def _validate_states(self, states: list[BatchedToken2WavState]) -> bool:
        total_layers = self.low.shape[0] + self.high.shape[0]
        for state in states:
            att = state.flow_cache.get("conformer_att_cache")
            cnn = state.flow_cache.get("conformer_cnn_cache")
            if not isinstance(att, torch.Tensor) or att.ndim != 5 or not isinstance(cnn, torch.Tensor):
                return False
            n = int(att.shape[3])
            if (
                n <= 0
                or n > self.history
                or n % 2 != 0
                or att.shape[0] != total_layers
                or att.shape[1] != 1
                or att.shape[2] != self.low.shape[2]
                or att.shape[4] != self.low.shape[4]
                or att.dtype != self.low.dtype
                or att.device != self.low.device
                or cnn.shape != (1, *self.cnn.shape[1:])
                or cnn.dtype != self.cnn.dtype
                or cnn.device != self.cnn.device
            ):
                return False
        return True

    def select(
        self,
        count: int,
        lengths: list[int],
        states: list[BatchedToken2WavState],
        *,
        device: torch.device,
        min_count: int = 2,
    ) -> tuple[int, int, torch.cuda.CUDAGraph, torch.Tensor] | None:
        if device.type != "cuda" or count < max(1, min_count) or count != len(lengths) or count != len(states):
            return None
        if min(lengths) < 2 or not self.graphs or not self.compatible(device):
            return None
        max_len = max(lengths)
        candidates = [(r * w, r, w, g, h) for (r, w), (g, h) in self.graphs.items() if r >= count and w >= max_len]
        if not candidates or not self._validate_states(states):
            return None
        _, rows, width, graph, hidden = min(candidates, key=lambda item: item[:3])
        return rows, width, graph, hidden

    def select_nonfinal(
        self,
        count: int,
        lengths: list[int],
        valid_lengths: list[int],
        states: list[BatchedToken2WavState],
        *,
        device: torch.device,
    ) -> tuple[int, int, torch.cuda.CUDAGraph, tuple[torch.Tensor, ...]] | None:
        if device.type != "cuda" or count < 1 or count != len(lengths) or count != len(states):
            return None
        if len(valid_lengths) != count or any(
            v < 2 or v != n - self.lookahead for n, v in zip(lengths, valid_lengths, strict=True)
        ):
            return None
        if not self.nonfinal_graphs or not self.compatible(device):
            return None
        max_len = max(lengths)
        candidates = [
            (r * w, r, w, g, outs) for (r, w), (g, outs) in self.nonfinal_graphs.items() if r >= count and w >= max_len
        ]
        if not candidates or not self._validate_states(states):
            return None
        _, rows, width, graph, outputs = min(candidates, key=lambda item: item[:3])
        return rows, width, graph, outputs

    def _load_caches(self, count: int, states: list[BatchedToken2WavState]) -> list[int]:
        caches = [s.flow_cache["conformer_att_cache"] for s in states]
        offsets = [self.history - int(c.shape[3]) for c in caches]
        self.cnn[:count].copy_(torch.cat([s.flow_cache["conformer_cnn_cache"] for s in states], dim=0))
        if not any(offsets):
            hist_half = self.history // 2
            self.low[:, :count].copy_(torch.cat([c[: self.split, :, :, :hist_half] for c in caches], dim=1))
            self.high[:, :count].copy_(torch.cat([c[self.split :] for c in caches], dim=1))
        else:
            for dst, (c, off) in enumerate(zip(caches, offsets, strict=True)):
                n = int(c.shape[3])
                if off:
                    self.low[:, dst, :, : off // 2].zero_()
                    self.high[:, dst, :, :off].zero_()
                self.low[:, dst, :, off // 2 :].copy_(c[: self.split, 0, :, : n // 2])
                self.high[:, dst, :, off:].copy_(c[self.split :, 0])
        return offsets

    def run_homogeneous(
        self,
        tokens: torch.Tensor,
        states: list[BatchedToken2WavState],
        *,
        min_count: int = 2,
    ) -> torch.Tensor | None:
        if tokens.ndim != 2 or tokens.dtype != self.tokens.dtype:
            return None
        batch_size, width = int(tokens.shape[0]), int(tokens.shape[1])
        picked = self.select(batch_size, [width] * batch_size, states, device=tokens.device, min_count=min_count)
        if picked is None:
            if (
                self.graphs
                and batch_size >= max(1, min_count)
                and width >= 2
                and len(states) == batch_size
                and self.compatible(tokens.device)
            ):
                chunk_rows = max((r for r, w in self.graphs if w >= width), default=0)
                if chunk_rows > 0 and batch_size > chunk_rows and self._validate_states(states):
                    parts: list[torch.Tensor] = []
                    for start in range(0, batch_size, chunk_rows):
                        end = min(start + chunk_rows, batch_size)
                        part = self.run_homogeneous(tokens[start:end], states[start:end], min_count=1)
                        if part is None:
                            return None
                        parts.append(part)
                    return torch.cat(parts, dim=0)
            return None
        rows, bucket_width, graph, hidden = picked
        if batch_size < rows or width < bucket_width:
            self.tokens[:rows].zero_()
        self.tokens[:batch_size, :width].copy_(tokens)
        self.lengths[:rows].fill_(width)
        offsets = self._load_caches(batch_size, states)
        self.offsets[:rows].zero_()
        if any(offsets):
            meta_gpu = self._meta_h2d_ring.copy_rows_to_device([offsets], self.tokens.device)
            self.offsets[:batch_size].copy_(meta_gpu[0])
        graph.replay()
        return hidden[:batch_size, : width * 2].clone()

    def run_ragged(
        self,
        sub_codes: list[list[int]],
        states: list[BatchedToken2WavState],
        terminal_idxs: list[int],
        *,
        device: torch.device,
        min_count: int = 2,
    ) -> list[torch.Tensor] | None:
        count = len(terminal_idxs)
        lengths = [len(sub_codes[i]) for i in terminal_idxs]
        term_states = [states[i] for i in terminal_idxs]
        picked = self.select(count, lengths, term_states, device=device, min_count=min_count)
        if picked is None:
            if self.graphs and count >= max(1, min_count) and min(lengths) >= 2 and self.compatible(device):
                max_len = max(lengths)
                chunk_rows = max((r for r, w in self.graphs if w >= max_len), default=0)
                if chunk_rows > 0 and count > chunk_rows and self._validate_states(term_states):
                    out_parts: list[torch.Tensor] = []
                    for start in range(0, count, chunk_rows):
                        sub_idxs = terminal_idxs[start : start + chunk_rows]
                        part = self.run_ragged(sub_codes, states, sub_idxs, device=device, min_count=1)
                        if part is None:
                            return None
                        out_parts.extend(part)
                    return out_parts
            return None
        rows, width, graph, hidden = picked
        offsets = self._load_caches(count, term_states)
        self._tokens_h2d_ring.copy_rows_to_device(
            [sub_codes[row_idx] for row_idx in terminal_idxs],
            device,
            rows=rows,
            cols=self.tokens.shape[1],
            zero_pad=True,
            dst=self.tokens[:rows],
        )
        unused = rows - count
        meta_gpu = self._meta_h2d_ring.copy_rows_to_device(
            [lengths + [width] * unused, offsets + [0] * unused],
            device,
        )
        self.lengths[:rows].copy_(meta_gpu[0])
        self.offsets[:rows].copy_(meta_gpu[1])
        graph.replay()
        out_all = hidden[:count].clone()
        return [out_all[dst : dst + 1, : lengths[dst] * 2] for dst in range(count)]

    def run_nonfinal_ragged(
        self,
        sub_codes: list[list[int]] | torch.Tensor,
        states: list[BatchedToken2WavState],
        idxs: list[int],
        *,
        lookahead: int,
        device: torch.device,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None:
        count = len(idxs)
        if lookahead != self.lookahead or not count:
            return None
        if isinstance(sub_codes, torch.Tensor):
            # A homogeneous batch already has all tokens on the caller stream.
            if (
                sub_codes.ndim != 2
                or sub_codes.shape[0] != len(states)
                or sub_codes.dtype != self.tokens.dtype
                or sub_codes.device != device
                or idxs != list(range(len(states)))
            ):
                return None
            lengths = [int(sub_codes.shape[1])] * count
        else:
            if len(sub_codes) != len(states) or any(i < 0 or i >= len(states) for i in idxs):
                return None
            lengths = [len(sub_codes[i]) for i in idxs]
        valid_lengths = [length - lookahead for length in lengths]
        nf_states = [states[i] for i in idxs]
        picked = self.select_nonfinal(count, lengths, valid_lengths, nf_states, device=device)
        if picked is None:
            if (
                self.nonfinal_graphs
                and count >= 1
                and lookahead == self.lookahead
                and min(valid_lengths) >= 2
                and self.compatible(device)
            ):
                max_len = max(lengths)
                chunk_rows = max((r for r, w in self.nonfinal_graphs if w >= max_len), default=0)
                if chunk_rows > 0 and count > chunk_rows and self._validate_states(nf_states):
                    out_nf: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                    for start in range(0, count, chunk_rows):
                        end = min(start + chunk_rows, count)
                        if isinstance(sub_codes, torch.Tensor):
                            part = self.run_nonfinal_ragged(
                                sub_codes[start:end],
                                states[start:end],
                                list(range(end - start)),
                                lookahead=lookahead,
                                device=device,
                            )
                        else:
                            part = self.run_nonfinal_ragged(
                                sub_codes,
                                states,
                                idxs[start:end],
                                lookahead=lookahead,
                                device=device,
                            )
                        if part is None:
                            return None
                        out_nf.extend(part)
                    return out_nf
            return None
        rows, width, graph, (hidden, cnn_low, cnn_high, next_low, next_high) = picked
        offsets = self._load_caches(count, nf_states)
        if isinstance(sub_codes, torch.Tensor):
            if count < rows or lengths[0] < width:
                self.tokens[:rows].zero_()
            self.tokens[:count, : lengths[0]].copy_(sub_codes)
        else:
            self._tokens_h2d_ring.copy_rows_to_device(
                [sub_codes[row_idx] for row_idx in idxs],
                device,
                rows=rows,
                cols=self.tokens.shape[1],
                zero_pad=True,
                dst=self.tokens[:rows],
            )
        unused = rows - count
        meta_gpu = self._meta_h2d_ring.copy_rows_to_device(
            [lengths + [width] * unused, valid_lengths + [width - lookahead] * unused, offsets + [0] * unused],
            device,
        )
        self.lengths[:rows].copy_(meta_gpu[0])
        self.valid_lengths[:rows].copy_(meta_gpu[1])
        self.offsets[:rows].copy_(meta_gpu[2])
        graph.replay()
        result: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for dst in range(count):
            vlen = valid_lengths[dst]
            off = offsets[dst]
            past = self.low[:, dst : dst + 1, :, off // 2 :]
            new = next_low[:, dst : dst + 1, :, :vlen]
            # The low-rate layers store two copies of the entire sequence.
            lower = torch.cat((past, new, past, new), dim=3)
            upper = torch.cat((self.high[:, dst : dst + 1, :, off:], next_high[:, dst : dst + 1, :, : vlen * 2]), dim=3)
            new_cnn = torch.cat(
                (
                    cnn_low[dst : dst + 1, :, vlen - 2 : vlen],
                    cnn_high[dst : dst + 1, :, vlen * 2 - 4 : vlen * 2],
                ),
                dim=2,
            )
            result.append((hidden[dst : dst + 1, : vlen * 2].clone(), new_cnn, torch.cat((lower, upper))))
        return result


class CausalVocoder:
    """Share weights and prompt features, keeping mutable stream caches per request."""

    _setup = None
    _cache_setup = False
    _stream_block_frames = CODES_PER_SECOND
    _first_flush_min = FIRST_FLUSH_MIN

    def __init__(
        self,
        model_path: Path,
        *,
        silence_prefix: bool = True,
        flow_steps: int = 10,
        flow_fp16: bool = False,
        cache_setup: bool = False,
        cuda_graphs: bool = False,
        hift_fp16: bool = False,
        warmup_variable_chunks: bool = False,
        stream_block_frames: int = CODES_PER_SECOND,
        first_flush_min: int = FIRST_FLUSH_MIN,
        cfm_float16: bool = False,
        causal_hift_fp32_f0: bool = True,
        causal_hift_cuda_graph: bool = True,
        causal_hift_block_frames: int = DEFAULT_CAUSAL_HIFT_BLOCK_FRAMES,
        setup_cache_size: int = 32,
        max_graph_batch: int = 16,
        att_slots: int | None = None,
        early_first_packet: bool = False,
        flow_cuda_relative_sdpa: bool = True,
        connector_config: dict[str, Any] | None = None,
    ):
        if not 1 <= flow_steps <= 16:
            raise ValueError("The causal Flow solver supports 1 to 16 steps.")
        if not 13 <= stream_block_frames <= CODES_PER_SECOND:
            raise ValueError("Expected a causal block of 13 to 25 frames")
        if not 8 <= first_flush_min <= stream_block_frames:
            raise ValueError("First flush must cover the causal delay and fit in a streaming block")
        self._first_flush_min = first_flush_min
        self._stream_block_frames = stream_block_frames
        self._cache_setup = cache_setup
        try:
            from stepaudio2 import Token2wav
        except ImportError as exc:
            raise ImportError("MiniCPM-o 5.5 speech synthesis requires minicpmo-utils[tts]>=2.0.2") from exc

        self.silence_prefix = silence_prefix
        self.early_first_packet = bool(early_first_packet)
        self._flow_backend: BatchedToken2Wav | None = None
        self._max_graph_batch = max(1, int(max_graph_batch))

        use_flow_fp16 = bool(cfm_float16 or flow_fp16)
        with set_default_torch_dtype(torch.float32):
            self.decoder = Token2wav(str(model_path), float16=use_flow_fp16, n_timesteps=flow_steps)
        if not hasattr(self.decoder, "prefix_wave_notch"):
            raise ValueError("MiniCPM-o 5.5 speech synthesis requires minicpmo-utils[tts]>=2.0.2")
        self.decoder.prefix_wave_notch = (6, 1.5) if silence_prefix else None
        self._size_solver_workspace()
        if cuda_graphs:
            from .causal_graphs import enable_causal_graphs

            with set_default_torch_dtype(torch.float32):
                enable_causal_graphs(self.decoder, hift_fp16=hift_fp16)
                reference = model_path.parent / "ref_audio_en.wav"
                if reference.is_file():
                    self._warmup(str(reference), variable_chunks=warmup_variable_chunks)
        elif _is_real_cuda_decoder(self.decoder):
            self._init_cuda_turbo(
                cfm_float16=use_flow_fp16,
                causal_hift_fp32_f0=causal_hift_fp32_f0,
                causal_hift_cuda_graph=causal_hift_cuda_graph,
                causal_hift_block_frames=causal_hift_block_frames,
                setup_cache_size=setup_cache_size,
                max_graph_batch=self._max_graph_batch,
                att_slots=att_slots,
                flow_cuda_relative_sdpa=flow_cuda_relative_sdpa,
                connector_config=connector_config,
            )

    @torch.inference_mode()
    def _warmup(self, reference: str, *, variable_chunks: bool = False) -> None:
        """Move first-use solver, FFT and convolution initialization off the first live unit."""
        decoder = copy(self.decoder)
        decoder.bounded_vocoder = copy(self.decoder.bounded_vocoder)
        lookahead = decoder.flow.pre_lookahead_len
        block = CODES_PER_SECOND + lookahead
        tails = range(CODES_PER_SECOND) if variable_chunks else (0,)
        for tail in tails:
            first = max(self._first_flush_min, block - tail)
            for _ in range(3):
                self._start_turn(decoder, reference)
                pending = [SILENCE_CODE] * first
                self._render(decoder, pending, False, False)
                for _ in range(3):
                    pending.extend([SILENCE_CODE] * CODES_PER_SECOND)
                    self._render(decoder, pending, True, False)
                pending.extend([SILENCE_CODE] * tail)
                self._render(decoder, pending, True, True)
        if self._stream_block_frames < CODES_PER_SECOND:
            for _ in range(3):
                self._start_turn(decoder, reference)
                pending = [SILENCE_CODE] * lookahead if self.silence_prefix else []
                for flushed, n in (
                    (False, self._stream_block_frames),
                    (True, CODES_PER_SECOND - self._stream_block_frames),
                ):
                    pending.extend([SILENCE_CODE] * n)
                    self._render(decoder, pending, flushed, False, unit_frames=n)
        self.evict_prompt("", reference)

    def _init_cuda_turbo(
        self,
        *,
        cfm_float16: bool,
        causal_hift_fp32_f0: bool,
        causal_hift_cuda_graph: bool,
        causal_hift_block_frames: int,
        setup_cache_size: int,
        max_graph_batch: int,
        att_slots: int | None,
        flow_cuda_relative_sdpa: bool,
        connector_config: dict[str, Any] | None,
    ) -> None:
        device = next(self.decoder.flow.parameters()).device
        if not hasattr(self.decoder, "mel_cache_len"):
            self.decoder.mel_cache_len = 8
        if not hasattr(self.decoder, "speech_window") or self.decoder.speech_window is None:
            self.decoder.speech_window = torch.ones(2, device=device, dtype=torch.float32)

        lookahead = int(getattr(self.decoder.flow, "pre_lookahead_len", 3))
        max_chunk_mel = _terminal_single_pass_tokens(lookahead, causal_hift_block_frames) * 2
        merged_connector = {
            "flow_cuda_relative_sdpa": flow_cuda_relative_sdpa,
            **(connector_config or {}),
            # decode_batch repacks transport packets into fixed-size vocoder blocks.
            "codec_chunk_frames": CODES_PER_SECOND,
            "codec_left_context_frames": lookahead,
            "initial_codec_chunk_frames": 0,
        }
        encoder_rows = list(range(1, min(max_graph_batch, 16) + 1))
        if max_graph_batch not in encoder_rows:
            encoder_rows.append(max_graph_batch)
        prefix = SILENCE_PREFIX_TOKENS if self.silence_prefix else 0
        self._first_unit_width = CODES_PER_SECOND + prefix
        onsets = {11 + prefix, self._first_unit_width}
        if self.early_first_packet:
            configured = int(merged_connector.get("tts_early_first_packet_tokens", 0) or 0)
            onsets.update((FIRST_FLUSH_MIN, FIRST_FLUSH_MIN + 1, configured + prefix))
        self._encoder_onsets = tuple(sorted(w for w in onsets if FIRST_FLUSH_MIN <= w < CODES_PER_SECOND + lookahead))
        # Exact unpadded B=1 onset widths (10..27) reuse the shared arena at ~0 MiB extra VRAM
        # and eliminate 6-28 ms eager FlowEncoder spikes on variable-length first chunks (0-ULP).
        self._b1_encoder_onsets = tuple(
            w for w in range(FIRST_FLUSH_MIN, CODES_PER_SECOND + lookahead) if w not in self._encoder_onsets
        )
        # Two prompts, each with three full-block histories. A short onset adds
        # its own key, two shifted histories and optionally one remainder.
        per_prompt = 3 + len(self._encoder_onsets) * (4 if self.early_first_packet else 3)
        b1_onset_budget = 2 * len(self._b1_encoder_onsets)

        # Initialize BatchedToken2Wav BEFORE optimizing CausalHiFT because
        # BatchedToken2Wav.__init__ calls hift.inference() once to prime CUDA,
        # which casts f0_predictor back to float64.
        # A 12-frame query changes FP32 reduction order even with identical masking.
        compact_queries = _COMPACT_QUERY_BUCKETS if cfm_float16 else (_COMPACT_QUERY_FRAMES, _MID_COMPACT_QUERY_FRAMES)
        self._flow_backend = BatchedToken2Wav(
            self.decoder,
            connector_config=merged_connector,
            cfm_graph_config={
                "enabled": True,
                "enable_whole_euler": True,
                "fused_body": True,
                "slot_pool": True,
                "max_graph_batch": max_graph_batch,
                "micro_batch_size": max_graph_batch,
                "capture_frames": sorted({*compact_queries, CODES_PER_SECOND * 2, max_chunk_mel}),
                "slot_pool_min_query_frames": max_chunk_mel,
                "max_graphs": 112 if max_graph_batch >= 32 else 64,
                "extra_graph_batches": (12, 24) if max_graph_batch >= 32 else (),
                "row_offset_merge": True,
                **({"att_slots": int(att_slots)} if att_slots is not None and att_slots > 0 else {}),
            },
            chunk_encoder_graph_config={
                "enabled": True,
                "rows": encoder_rows,
                "capture_after": 2,
                "max_graphs": max(24, 2 * len(encoder_rows) * per_prompt + b1_onset_budget + 2),
            },
            encoder_graph_config={"enabled": True, "rows": encoder_rows, "max_graph_batch": max_graph_batch},
            hift_graph_config={"enabled": False},
            setup_cache_size=int(setup_cache_size),
            cfm_tf32=False,  # The enclosing stage owns precision during warmup, prefetch and forward.
            cfm_float16=bool(cfm_float16),
        )
        # Missing default audio, skipped warmup and cache misses must all stay eager.
        encoder_graph = self._flow_backend._chunk_encoder_graph
        if encoder_graph is not None:
            encoder_graph.capture_on_request = False
        _optimize_causal_hift(
            self.decoder,
            block_frames=causal_hift_block_frames,
            fp32_f0=causal_hift_fp32_f0,
            use_cuda_graph=causal_hift_cuda_graph,
        )
        logger.info(
            "MiniCPM-o 5.5 Stage 2 BatchedFlow ready on %s "
            "(whole_euler=%s, fused_body=%s, cfm_float16=%s, max_graph_batch=%d)",
            device,
            self._flow_backend._whole_euler_active(),
            self._flow_backend._ragged_fused_body,
            cfm_float16,
            max_graph_batch,
        )

    def _size_solver_workspace(self) -> None:
        """Keep the per-session flow caches at the number of active Euler steps."""
        solver = self.decoder.flow.decoder
        steps = self.decoder.n_timesteps
        for name in ("cnn_cache_buffer", "att_cache_buffer"):
            buffer = getattr(solver, name)
            if buffer.shape[0] > steps:
                setattr(solver, name, buffer.new_zeros((steps, *buffer.shape[1:])))

    def prefetch_prompt_cpu(self, prompt_cache_id: str, prompt_wav: str, workers: int) -> bool:
        flow_backend = getattr(self, "_flow_backend", None)
        if flow_backend is None:
            return False
        return flow_backend.prefetch_prompt_cpu(prompt_cache_id, prompt_wav, workers)

    def prepare_prompt(self, prompt_cache_id: str, prompt_wav: str):
        flow_backend = getattr(self, "_flow_backend", None)
        if flow_backend is None:
            return None
        return flow_backend.prepare_prompt(prompt_cache_id, prompt_wav)

    def setup_batch(self, features: Any, batch_size: int):
        flow_backend = getattr(self, "_flow_backend", None)
        if flow_backend is None:
            return None
        return flow_backend.setup_batch(features, batch_size)

    def has_cached_setup(self, features: Any) -> bool:
        flow_backend = getattr(self, "_flow_backend", None)
        if flow_backend is None or features is None:
            return False
        return flow_backend.has_cached_setup(features)

    def evict_prompt(self, cache_id: str, path: str) -> None:
        flow_backend = getattr(self, "_flow_backend", None)
        if flow_backend is not None:
            flow_backend.evict_prompt(cache_id, path)
        self.decoder.cache.pop(path, None)
        if self._setup is not None and self._setup[0] == path:
            self._setup = None

    @classmethod
    def _clone_value(cls, value):
        if isinstance(value, torch.Tensor):
            return value.clone(memory_format=torch.contiguous_format)
        if isinstance(value, dict):
            return {k: cls._clone_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._clone_value(v) for v in value]
        if type(value) is tuple:
            return tuple(cls._clone_value(v) for v in value)
        return copy(value)

    @classmethod
    def _clone_cache(cls, cache):
        return {name: cls._clone_value(value) for name, value in cache.items()}

    def _start_turn(self, decoder, prompt: str) -> None:
        if self._cache_setup and self._setup is not None and self._setup[0] == prompt:
            _, flow, hift = self._setup
            decoder.stream_cache = self._clone_cache(flow)
            decoder.hift_cache_dict = self._clone_cache(hift)
            decoder._stream_prompt = prompt
            return
        decoder.set_stream_cache(prompt)
        if self._cache_setup:
            self._setup = (prompt, self._clone_cache(decoder.stream_cache), self._clone_cache(decoder.hift_cache_dict))

    @staticmethod
    def _unit_frames(item: _WorkItem, pending: list[int]) -> tuple[int, int]:
        """Preserve the opening unit's cadence across a split at the connector."""
        if item.previous is not None and item.previous.token2wav.partial_frames:
            remaining = CODES_PER_SECOND - item.previous.token2wav.partial_frames
            if item.tts_is_last_chunk and not item.last_chunk:
                pending.extend([SILENCE_CODE] * (remaining - len(item.tokens)))
            return remaining, 0
        if 13 <= len(item.tokens) < CODES_PER_SECOND and not item.last_chunk and not item.tts_is_last_chunk:
            return len(item.tokens), len(item.tokens)
        return CODES_PER_SECOND, 0

    def decode(self, item: _WorkItem) -> tuple[torch.Tensor, _TurnState]:
        """Consume fresh codes, retaining the causal lookahead across units."""
        if getattr(self, "_flow_backend", None) is not None:
            results = self.decode_batch([item])
            return results[0]

        decoder = copy(self.decoder)
        decoder.bounded_vocoder = copy(self.decoder.bounded_vocoder)
        if item.previous is None or not item.previous.token2wav.started:
            self._start_turn(decoder, item.prompt_wav)
            pending = [SILENCE_CODE] * SILENCE_PREFIX_TOKENS if self.silence_prefix else []
            decoder.prefix_mel_floor_frames = 2 if self.silence_prefix else 0
            flushed = False
        else:
            previous = item.previous.token2wav
            decoder.stream_cache = previous.flow_cache
            decoder.hift_cache_dict = previous.hift_cache
            decoder._stream_prompt = item.prompt_wav
            pending = list(previous.pending)
            decoder.prefix_mel_floor_frames = previous.mel_floor
            flushed = previous.flushed

        pending.extend(item.tokens.tolist())
        unit_frames, partial = self._unit_frames(item, pending)
        audio = self._render(decoder, pending, flushed, item.last_chunk, unit_frames=unit_frames)
        if not item.last_chunk:
            self._isolate_flow_cache(decoder)
        state = _TurnState(
            decoder.stream_cache,
            decoder.hift_cache_dict,
            pending=tuple(pending),
            flushed=flushed or bool(audio.numel()),
            mel_floor=decoder.prefix_mel_floor_frames,
            partial_frames=partial,
        )
        return audio, state

    @torch.inference_mode()
    def decode_batch(
        self,
        items: list[_WorkItem],
        *,
        async_cuda_audio: bool = False,
    ) -> list[tuple[torch.Tensor, _TurnState]]:
        """Decode a batch of concurrent items using batched CUDA-graphed Flow and CausalHiFT."""
        flow_backend = getattr(self, "_flow_backend", None)
        if flow_backend is None:
            return [self.decode(item) for item in items]
        if not items:
            return []

        lookahead = int(self.decoder.flow.pre_lookahead_len)
        block = CODES_PER_SECOND + lookahead
        device = next(self.decoder.flow.parameters()).device
        bv = self.decoder.bounded_vocoder
        source_cache_len = int(self.decoder.source_cache_len)
        hop_samples = int(self.decoder.hop_samples)
        prefix_wave_notch = self.decoder.prefix_wave_notch

        # 1. Initialize per-row states (hitting prompt & setup_batch LRU caches in ~0.02 ms).
        # Batch uncached cold multi-voice prompt extractions in one GPU pass when supported
        # by the underlying Token2wav core (4.5 wrapper) and >=2 voices miss.
        prompt_features_cache = getattr(flow_backend, "_prompt_features", None)
        if (
            isinstance(prompt_features_cache, dict)
            and callable(getattr(flow_backend, "prepare_prompt_batch", None))
            and getattr(getattr(flow_backend, "_token2wav", None), "_core", None) is not None
        ):
            missing_keys: list[tuple[str, str]] = []
            seen_missing: set[tuple[str, str]] = set()
            for item in items:
                pk = (item.prompt_cache_id, item.prompt_wav)
                if pk not in prompt_features_cache and pk not in seen_missing:
                    seen_missing.add(pk)
                    missing_keys.append(pk)
            if len(missing_keys) >= 2:
                flow_backend.prepare_prompt_batch(missing_keys, self._max_graph_batch)
        # Keep setup_batch(features, 1) so cold distinct voices reuse the startup-captured
        # ('whole_euler', 1, 300, 0) graph with zero live Whole-Euler captures.
        rows: list[_ActiveDecodeRow] = []
        early_first = bool(getattr(self, "early_first_packet", False))
        for item in items:
            prompt_key = (item.prompt_cache_id, item.prompt_wav)
            features = flow_backend.prepare_prompt(*prompt_key)
            if item.previous is None or not item.previous.token2wav.started:
                initial_flow = flow_backend.setup_batch(features, 1)[0].flow_cache
                hift_cache = _new_bounded_vocoder_cache(bv)
                pending = [SILENCE_CODE] * SILENCE_PREFIX_TOKENS if self.silence_prefix else []
                mel_floor = 2 if self.silence_prefix else 0
                flushed = False
                early_first_pending = False
            else:
                previous = item.previous.token2wav
                initial_flow = previous.flow_cache
                # A failed later step must leave the previous turn usable.
                hift_cache = _copy_vocoder_cache(previous.hift_cache)
                pending = list(previous.pending)
                mel_floor = previous.mel_floor
                flushed = previous.flushed
                early_first_pending = bool(getattr(previous, "early_first_pending", False))
            pending.extend(item.tokens.tolist())
            unit_frames, partial = (CODES_PER_SECOND, 0) if early_first else self._unit_frames(item, pending)
            rows.append(
                _ActiveDecodeRow(
                    item=item,
                    prompt_key=prompt_key,
                    features=features,
                    flow_cache=initial_flow,
                    hift_cache=hift_cache,
                    pending=pending,
                    flushed=flushed,
                    mel_floor=mel_floor,
                    unit_frames=unit_frames,
                    partial_frames=partial,
                    early_first_pending=early_first_pending,
                )
            )

        def vocode_rows(batch_rows: list[_ActiveDecodeRow], mels: list[torch.Tensor], *, final: bool) -> None:
            speeches = None
            if len(batch_rows) > 1:
                if final:
                    speeches = _batched_vocode_final(
                        bv,
                        mels,
                        [r.hift_cache for r in batch_rows],
                        source_cache_len=source_cache_len,
                        hop_samples=hop_samples,
                        prefix_wave_notch=prefix_wave_notch,
                        max_batch=self._max_graph_batch,
                    )
                else:
                    speeches = _batched_vocode_nonfinal(
                        bv,
                        mels,
                        [r.hift_cache for r in batch_rows],
                        source_cache_len=source_cache_len,
                        hop_samples=hop_samples,
                        prefix_wave_notch=prefix_wave_notch,
                    )
            if speeches is None:
                speeches = [
                    _vocode_single(
                        bv,
                        mel,
                        row.hift_cache,
                        last_chunk=final,
                        source_cache_len=source_cache_len,
                        hop_samples=hop_samples,
                        prefix_wave_notch=prefix_wave_notch,
                    )
                    for row, mel in zip(batch_rows, mels, strict=True)
                ]
            for row, speech in zip(batch_rows, speeches, strict=True):
                row.parts.append(speech.reshape(-1))

        # 2. Round-robin batched Flow + CausalHiFT execution across all active rows.
        bv_block_frames = int(getattr(bv, "block_frames", 0))
        terminal_max = _terminal_single_pass_tokens(lookahead, bv_block_frames)
        terminal_threshold = (terminal_max + 1) if bv_block_frames >= block * 2 else block
        while True:
            step_entries: list[tuple[_ActiveDecodeRow, list[int], bool]] = []
            for row in rows:
                row_block = row.unit_frames + lookahead
                if row.item.last_chunk:
                    # Decode <= terminal_max (e.g. 28-29 tokens = 56-58 mel frames) in ONE
                    # final pass instead of splitting off 3-4 tail tokens into a 2nd 10-step solve.
                    threshold = terminal_threshold if row_block == block else row_block
                elif not row.flushed:
                    threshold = self._first_flush_min
                elif (
                    early_first
                    and row.early_first_pending
                    and (getattr(row.item, "segment_end", False) or getattr(row.item, "tts_is_last_chunk", False))
                    and len(row.pending) > lookahead
                ):
                    # Flush the remainder of Unit 1 right after an early first packet
                    # (e.g., 3 lookahead + 18 remaining = 21 codes -> 0.72s) so Unit 1
                    # completes continuously with zero playback underrun, without affecting
                    # full-block high-concurrency batches.
                    threshold = min(block, len(row.pending))
                else:
                    threshold = row_block
                if len(row.pending) >= threshold:
                    codes = row.pending[:row_block]
                    del row.pending[: len(codes) - lookahead]
                    if not row.flushed:
                        row.flushed = True
                        row.early_first_pending = early_first and len(codes) < block
                    elif row.early_first_pending:
                        row.early_first_pending = False
                    step_entries.append((row, codes, False))
                elif row.item.last_chunk and not row.final_done:
                    if self.silence_prefix and not row.flushed and not row.parts and len(row.pending) < 8:
                        row.pending.extend([SILENCE_CODE] * (8 - len(row.pending)))
                    codes = row.pending.copy()
                    row.pending.clear()
                    row.final_done = True
                    step_entries.append((row, codes, True))
            if not step_entries:
                break

            # Partition into empty-final vocoder flushes vs Flow-backed entries.
            final_rows: list[_ActiveDecodeRow] = []
            flow_entries: list[tuple[_ActiveDecodeRow, list[int], bool]] = []
            for row, codes, is_last in step_entries:
                if not codes:
                    final_rows.append(row)
                else:
                    flow_entries.append((row, codes, is_last))

            final_mels = [row.hift_cache["mel"][:, :, :0] for row in final_rows]
            # A delayed flush can fail after other groups have advanced their slots.
            # Each replay writes free frames and replaces the layout, so retaining
            # this round's old layouts is sufficient without copying any K/V data.
            prior_layouts = []
            for row, _, _ in step_entries:
                handle = row.flow_cache.get("estimator_att_cache")
                if isinstance(handle, ResidentAttCache):
                    prior_layouts.append((handle, handle.layout))

            def restore_prior_layouts() -> None:
                for handle, layout in prior_layouts:
                    handle.layout = layout

            def _vocode_nonfinal_grouped(nf_rows: list[_ActiveDecodeRow], nf_mels: list[torch.Tensor]) -> None:
                if len(nf_rows) <= 1:
                    if nf_rows:
                        vocode_rows(nf_rows, nf_mels, final=False)
                    return
                groups: dict[tuple[Any, ...], list[tuple[_ActiveDecodeRow, torch.Tensor]]] = {}
                serial_rows: list[tuple[_ActiveDecodeRow, torch.Tensor]] = []
                pad = self._max_graph_batch > 1 and getattr(bv, "_supports_step1_padding", False) is True
                for r, m in zip(nf_rows, nf_mels, strict=True):
                    # Multi-block rows must go through stream(), even for matching prefixes.
                    shape = _vocode_process_shape(bv, r.hift_cache, int(m.shape[2]), finalize=False)
                    if shape is None:
                        serial_rows.append((r, m))
                        continue
                    key = _vocode_step1_prefix_key(bv, r.hift_cache) if pad else shape
                    if key is None:
                        serial_rows.append((r, m))
                    else:
                        groups.setdefault((key, m.device), []).append((r, m))
                for pairs in groups.values():
                    if pad:
                        pairs.sort(key=lambda pair: int(pair[1].shape[2]), reverse=True)
                    for start in range(0, len(pairs), self._max_graph_batch):
                        sub = pairs[start : start + self._max_graph_batch]
                        vocode_rows([r for r, _ in sub], [m for _, m in sub], final=False)
                for r, m in serial_rows:
                    vocode_rows([r], [m], final=False)

            # Group by (prompt_mel_len, device, dtype) when Whole-Euler ragged slot-pool
            # batching is active; fall back to exact-shape groups for single-row or
            # non-ragged batches (keeping B=1 100% untouched).
            ragged_active = (
                device.type == "cuda"
                and len(flow_entries) >= 2
                and callable(getattr(flow_backend, "_whole_euler_ragged_active", None))
                and bool(flow_backend._whole_euler_ragged_active())
            )
            ragged_buckets: dict[tuple[Any, ...], list[tuple[_ActiveDecodeRow, list[int], bool]]] = {}
            exact_entries: list[tuple[_ActiveDecodeRow, list[int], bool]] = []
            for entry in flow_entries:
                row, codes, is_last = entry
                mels = getattr(row.features, "mels", None)
                if ragged_active and mels is not None and len(codes) <= (terminal_max if is_last else block):
                    bkey = (int(mels.shape[1]), device, getattr(mels, "dtype", None))
                    ragged_buckets.setdefault(bkey, []).append(entry)
                else:
                    exact_entries.append(entry)

            for bucket in ragged_buckets.values():
                # If a bucket already collapses into one homogeneous exact group, route it
                # through the zero-mask exact path below.
                exact_sigs = {
                    (is_last, len(codes), state_shape_signature(BatchedToken2WavState(row.flow_cache, {})))
                    for row, codes, is_last in bucket
                }
                if len(bucket) < 2 or len(exact_sigs) == 1:
                    exact_entries.extend(bucket)
                    continue
                # Sort descending by (len(codes), not is_last, conformer history) so wider
                # steady chunks with matching histories fill full homogeneous sub-batches
                # (hitting FlowEncoder + HiFT graphs) and shorter terminal chunks pack into
                # compact Whole-Euler buckets.
                ordered = sorted(
                    bucket,
                    key=lambda e: (
                        len(e[1]),
                        not e[2],
                        int(e[0].flow_cache["conformer_att_cache"].shape[3])
                        if isinstance(e[0].flow_cache.get("conformer_att_cache"), torch.Tensor)
                        and e[0].flow_cache["conformer_att_cache"].ndim >= 4
                        else 0,
                    ),
                    reverse=True,
                )
                for start in range(0, len(ordered), self._max_graph_batch):
                    sub = ordered[start : start + self._max_graph_batch]
                    sub_sigs = {
                        (is_last, len(codes), state_shape_signature(BatchedToken2WavState(row.flow_cache, {})))
                        for row, codes, is_last in sub
                    }
                    if len(sub) < 2 or len(sub_sigs) == 1:
                        exact_entries.extend(sub)
                        continue
                    sub_rows = [e[0] for e in sub]
                    sub_codes = [e[1] for e in sub]
                    sub_last = [e[2] for e in sub]
                    try:
                        row_mels_raw, next_flow_caches = self._run_flow_ragged_batch(
                            flow_backend,
                            sub_codes,
                            sub_rows,
                            sub_last,
                            device=device,
                        )
                    except Exception:
                        restore_prior_layouts()
                        raise
                    nf_rows: list[_ActiveDecodeRow] = []
                    nf_mels: list[torch.Tensor] = []
                    for idx, row in enumerate(sub_rows):
                        row.flow_cache = next_flow_caches[idx]
                        mel_row = row_mels_raw[idx].float()
                        mel_row, row.mel_floor = _apply_prefix_mel_floor(mel_row, row.mel_floor)
                        if sub_last[idx]:
                            final_rows.append(row)
                            final_mels.append(mel_row)
                        else:
                            nf_rows.append(row)
                            nf_mels.append(mel_row)
                    try:
                        _vocode_nonfinal_grouped(nf_rows, nf_mels)
                    except Exception:
                        restore_prior_layouts()
                        raise

            flow_groups: dict[tuple[Any, ...], list[tuple[_ActiveDecodeRow, list[int], bool]]] = {}
            for row, codes, is_last in exact_entries:
                sig = state_shape_signature(BatchedToken2WavState(row.flow_cache, {}))
                mels = getattr(row.features, "mels", None)
                if mels is not None:
                    # Cross-voice Flow batching: equal prompt mel length & cache shape;
                    # _batch_conditioning projects each speaker at M=1 to preserve parity.
                    group_key = (is_last, len(codes), int(mels.shape[1]), sig, device, getattr(mels, "dtype", None))
                else:
                    group_key = (is_last, len(codes), row.prompt_key, sig)
                flow_groups.setdefault(group_key, []).append((row, codes, is_last))

            # Run batched Flow + batched CausalHiFT per shape-matched group.
            for group in flow_groups.values():
                for start in range(0, len(group), self._max_graph_batch):
                    sub = group[start : start + self._max_graph_batch]
                    sub_rows = [entry[0] for entry in sub]
                    sub_codes = [entry[1] for entry in sub]
                    is_last = sub[0][2]

                    # FlowEncoderGraphs precaptures token buffers with dtype=torch.long;
                    # matching int64 here avoids silent dtype-mismatch misses to eager.
                    tokens_t = _get_h2d_ring(self).copy_rows_to_device(sub_codes, device)
                    batch_features = (
                        sub_rows[0].features
                        if len({r.prompt_key for r in sub_rows}) == 1
                        else [r.features for r in sub_rows]
                    )
                    try:
                        chunk_mels, next_flow_caches = self._run_flow_batch(
                            flow_backend,
                            tokens_t,
                            batch_features,
                            [BatchedToken2WavState(r.flow_cache, {}) for r in sub_rows],
                            last_chunk=is_last,
                        )
                    except Exception:
                        restore_prior_layouts()
                        raise

                    # Apply per-row prefix mel floor and prepare [1, 80, T] float32 mels.
                    row_mels: list[torch.Tensor] = []
                    if len(sub_rows) > 1 and all(r.mel_floor == sub_rows[0].mel_floor for r in sub_rows):
                        common_floor = int(sub_rows[0].mel_floor)
                        chunk_mels_f = chunk_mels if chunk_mels.dtype == torch.float32 else chunk_mels.float()
                        floor_frames = min(common_floor, int(chunk_mels_f.shape[2]))
                        next_floor = max(common_floor - floor_frames, 0)
                        if floor_frames > 0:
                            chunk_mels_f = chunk_mels_f.clone()
                            chunk_mels_f[:, :, :floor_frames] = chunk_mels_f.amin(dim=2, keepdim=True)
                        for idx, row in enumerate(sub_rows):
                            row.flow_cache = next_flow_caches[idx]
                            row.mel_floor = next_floor
                            row_mels.append(chunk_mels_f[idx : idx + 1])
                    else:
                        for idx, row in enumerate(sub_rows):
                            row.flow_cache = next_flow_caches[idx]
                            mel_row = chunk_mels[idx : idx + 1].float()
                            mel_row, row.mel_floor = _apply_prefix_mel_floor(mel_row, row.mel_floor)
                            row_mels.append(mel_row)

                    if is_last:
                        final_rows.extend(sub_rows)
                        final_mels.extend(row_mels)
                    else:
                        try:
                            vocode_rows(sub_rows, row_mels, final=False)
                        except Exception:
                            restore_prior_layouts()
                            raise

            if final_rows:
                try:
                    vocode_rows(final_rows, final_mels, final=True)
                except Exception:
                    restore_prior_layouts()
                    raise

        # 3. Assemble final waveforms and immutable _TurnState per row.
        assembled_gpu: list[torch.Tensor | None] = []
        cuda_indices: list[int] = []
        cuda_tensors: list[torch.Tensor] = []
        cuda_dev: torch.device | None = None
        for idx, row in enumerate(rows):
            if not row.parts:
                assembled_gpu.append(None)
                continue
            audio = (
                row.parts[0].to(dtype=torch.float32)
                if len(row.parts) == 1
                else torch.cat([part.to(dtype=torch.float32) for part in row.parts], dim=0)
            )
            target = row.unit_frames * (SAMPLE_RATE // CODES_PER_SECOND)
            if not early_first and not row.item.last_chunk and 0 < audio.numel() < target:
                audio = F.pad(audio, (target - audio.numel(), 0))
            assembled_gpu.append(audio)
            if audio.is_cuda and audio.numel() > 0:
                if cuda_dev is None:
                    cuda_dev = audio.device
                if audio.device == cuda_dev:
                    cuda_indices.append(idx)
                    cuda_tensors.append(audio)

        cpu_audios: list[torch.Tensor | None] = [None] * len(rows)
        self._last_async_finite_check: torch.Tensor | None = None
        if cuda_tensors and cuda_dev is not None and torch.cuda.is_available():
            lengths = [int(t.numel()) for t in cuda_tensors]
            if async_cuda_audio:
                # Pack into one freshly owned GPU slab so OmniGenerationAsyncOutput
                # copies all waveforms in a single pinned async DMA on output_copy_stream
                # without blocking execute_model or aliasing any CUDA graph buffer.
                cat_gpu = cuda_tensors[0].clone() if len(cuda_tensors) == 1 else torch.cat(cuda_tensors, dim=0)
                self._last_async_finite_check = torch.isfinite(cat_gpu).all()
                for idx, sl in zip(cuda_indices, cat_gpu.split(lengths), strict=True):
                    cpu_audios[idx] = sl
            else:
                cat_gpu = cuda_tensors[0] if len(cuda_tensors) == 1 else _stack_or_view_flat(cuda_tensors)
                cpu_copy = self._stage_audio(cat_gpu)
                if cpu_copy is not None:
                    for idx, sl in zip(cuda_indices, cpu_copy.split(lengths), strict=True):
                        cpu_audios[idx] = sl

        results: list[tuple[torch.Tensor, _TurnState]] = []
        for idx, row in enumerate(rows):
            audio = cpu_audios[idx]
            if audio is None:
                raw_audio = assembled_gpu[idx]
                if raw_audio is None:
                    audio = torch.empty(0, dtype=torch.float32)
                else:
                    audio = raw_audio.cpu()
                    if not torch.isfinite(audio).all():
                        raise RuntimeError("Causal vocoder returned non-finite audio")
            state = _TurnState(
                row.flow_cache,
                row.hift_cache,
                pending=tuple(row.pending),
                flushed=row.flushed or bool(audio.numel()),
                mel_floor=row.mel_floor,
                partial_frames=row.partial_frames,
                early_first_pending=row.early_first_pending,
            )
            results.append((audio, state))
        return results

    def _stage_audio(self, audio: torch.Tensor) -> torch.Tensor | None:
        """Drain one CUDA stream into reusable pins, or fall back to per-row copies on pin allocation failure."""
        audio_pin = getattr(self, "_d2h_audio_pin", None)
        finite_pin = getattr(self, "_d2h_finite_pin", None)
        try:
            # The persistent slabs can outlive the inference context that creates them.
            if audio_pin is None or audio_pin.numel() < audio.numel():
                with torch.inference_mode(False):
                    audio_pin = torch.empty(audio.numel(), dtype=torch.float32, device="cpu", pin_memory=True)
                self._d2h_audio_pin = audio_pin
            if finite_pin is None:
                with torch.inference_mode(False):
                    finite_pin = torch.empty((), dtype=torch.bool, device="cpu", pin_memory=True)
                self._d2h_finite_pin = finite_pin
        except torch.OutOfMemoryError:
            return None

        view = audio_pin[: audio.numel()]
        stream = torch.cuda.current_stream(audio.device)
        try:
            view.copy_(audio, non_blocking=True)
            finite_pin.copy_(torch.isfinite(audio).all(), non_blocking=True)
            stream.synchronize()
        except Exception:
            # Return both slabs to PyTorch's stream-aware pinned allocator.
            self._d2h_audio_pin = self._d2h_finite_pin = None
            raise
        if not finite_pin.item():
            raise RuntimeError("Causal vocoder returned non-finite audio")
        return view.clone()

    @staticmethod
    def _run_flow_batch(
        flow_backend: BatchedToken2Wav,
        tokens: torch.Tensor,
        features: Any,
        states: list[BatchedToken2WavState],
        *,
        last_chunk: bool,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Run Flow Conformer encoder + Whole-Euler CFM CUDA Graph for a homogeneous batch."""
        batch_size = int(tokens.shape[0])
        prompt_lengths, projected_speakers = flow_backend._batch_conditioning(features, batch_size)
        prompt_len = max(prompt_lengths)
        att_keep = (prompt_len, flow_backend._flow_cache_suffix)
        with flow_backend._autocast(tokens.device):
            # Padding changes FP32 reduction shapes. Keep singleton requests on
            # the original exact graph/eager path, including non-final misses,
            # except long-reference overflows whose history exceeds the default
            # prompt's graph capacity.
            primary_term = getattr(flow_backend, "_minicpmo55_terminal_flow_graphs", None)
            overflow_flow = getattr(flow_backend, "_minicpmo55_overflow_flow_graphs", None)
            if getattr(getattr(flow_backend, "flow", None), "training", False):
                primary_term = None
                overflow_flow = None
            term_graphs = primary_term if batch_size > 1 else None
            primary_hist = primary_term.history if primary_term is not None else 402
            use_overflow_flow = overflow_flow is not None and all(
                isinstance(s.flow_cache.get("conformer_att_cache"), torch.Tensor)
                and s.flow_cache["conformer_att_cache"].ndim >= 4
                and int(s.flow_cache["conformer_att_cache"].shape[3]) > primary_hist
                for s in states
            )
            term_hidden = (
                term_graphs.run_homogeneous(tokens, states) if last_chunk and term_graphs is not None else None
            )
            if term_hidden is None and last_chunk and batch_size == 1 and primary_term is not None:
                # Reuse precaptured B=1 terminal FlowEncoder graphs (+0 MiB VRAM,
                # -4.2 ms vs eager) when either: (a) width > min_bucket (19..29
                # tokens, e.g. single-pass long terminal flushes) or (b) exact
                # unpadded geometry (hist == primary_term.history and exact width
                # bucket, literal 0-ULP). Short C=1 turns (hist < 400, w <= 18)
                # remain on the exact eager path.
                tok_w = int(tokens.shape[1])
                att0 = states[0].flow_cache.get("conformer_att_cache")
                hist0 = int(att0.shape[3]) if isinstance(att0, torch.Tensor) and att0.ndim >= 4 else -1
                term_graph_map = getattr(primary_term, "graphs", None)
                if isinstance(term_graph_map, dict) and term_graph_map:
                    min_term_w = min((w for r, w in term_graph_map if r >= 1), default=0)
                    if (min_term_w > 0 and tok_w > min_term_w) or (
                        hist0 == primary_term.history and (1, tok_w) in term_graph_map
                    ):
                        term_hidden = primary_term.run_homogeneous(tokens, states, min_count=1)
            if term_hidden is None and last_chunk and use_overflow_flow and overflow_flow is not None:
                term_hidden = overflow_flow.run_homogeneous(tokens, states, min_count=1)
            if term_hidden is not None:
                hidden = term_hidden
                conformer_cnn = conformer_att = None
                flow_cache = flow_backend._stack_flow_cache(states, include_conformer=False)
            else:
                graphed = (
                    flow_backend._graph_encode(tokens, states, last_chunk=True)
                    if last_chunk
                    else flow_backend._graph_encode(tokens, states)
                )
                if graphed is None and not last_chunk and (term_graphs is not None or use_overflow_flow):
                    lookahead = int(getattr(getattr(flow_backend, "flow", None), "pre_lookahead_len", 3))
                    nf_res = (
                        term_graphs.run_nonfinal_ragged(
                            tokens,
                            states,
                            list(range(batch_size)),
                            lookahead=lookahead,
                            device=tokens.device,
                        )
                        if term_graphs is not None
                        else None
                    )
                    if nf_res is None and use_overflow_flow and overflow_flow is not None:
                        nf_res = overflow_flow.run_nonfinal_ragged(
                            tokens,
                            states,
                            list(range(batch_size)),
                            lookahead=lookahead,
                            device=tokens.device,
                        )
                    if nf_res is not None:
                        graphed = (
                            torch.cat([row[0] for row in nf_res], dim=0),
                            torch.cat([row[1] for row in nf_res], dim=0),
                            torch.cat([row[2] for row in nf_res], dim=1),
                        )
                flow_cache = flow_backend._stack_flow_cache(states, include_conformer=graphed is None)
                hidden, conformer_cnn, conformer_att = graphed or flow_backend._encode_chunk(
                    tokens,
                    last_chunk=last_chunk,
                    cnn_cache=flow_cache["conformer_cnn_cache"],
                    att_cache=flow_cache["conformer_att_cache"],
                    precaptured_checked=True,
                )
            est_att_cache = [state.flow_cache["estimator_att_cache"] for state in states]
            overflow_discard = (
                [True] * batch_size
                if last_chunk
                and callable(getattr(flow_backend, "_overflows_slot_pool", None))
                and flow_backend._overflows_slot_pool(est_att_cache, int(hidden.shape[1]))
                else None
            )
            chunk_mel, estimator_cnn, estimator_att = flow_backend._decode_cfm(
                hidden.transpose(1, 2).contiguous(),
                projected_speakers,
                None,
                cnn_cache=flow_cache["estimator_cnn_cache"],
                att_cache=est_att_cache,
                att_keep=att_keep,
                prompt_lengths=prompt_lengths,
                discard_att_rows=overflow_discard,
            )
        if last_chunk:
            return chunk_mel, [state.flow_cache for state in states]
        trimmed_conformer_att = flow_backend._trim_conformer_cache(conformer_att, prompt_len)
        split_kwargs: dict[str, Any] = {"estimator_att_keep": att_keep}
        supports_owned = getattr(flow_backend, "_supports_conformer_att_owned", False)
        if supports_owned and BatchedToken2Wav._owns_trimmed_conformer_att(conformer_att, trimmed_conformer_att):
            split_kwargs["conformer_att_owned"] = True
        new_flow = flow_backend._split_flow_cache(
            {
                "conformer_cnn_cache": conformer_cnn,
                "conformer_att_cache": trimmed_conformer_att,
                "estimator_cnn_cache": estimator_cnn,
                "estimator_att_cache": estimator_att,
            },
            batch_size,
            **split_kwargs,
        )
        for cache, row_prompt_len in zip(new_flow, prompt_lengths, strict=True):
            if row_prompt_len != prompt_len:
                cache["conformer_att_cache"] = flow_backend._trim_conformer_cache(
                    cache["conformer_att_cache"], row_prompt_len
                )
            cache["estimator_att_cache"] = _trim_streaming_cache(
                cache["estimator_att_cache"], row_prompt_len, flow_backend._flow_cache_suffix
            )
        return chunk_mel, new_flow

    @staticmethod
    def _run_flow_ragged_batch(
        flow_backend: BatchedToken2Wav,
        sub_codes: list[list[int]],
        sub_rows: list[_ActiveDecodeRow],
        sub_last: list[bool],
        *,
        device: torch.device,
    ) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
        """Run mixed-length / mixed-cache Flow rows in one ragged Whole-Euler CFM replay."""
        batch_size = len(sub_rows)
        states = [BatchedToken2WavState(r.flow_cache, {}) for r in sub_rows]
        encoder_groups: dict[tuple[Any, ...], list[int]] = {}
        for idx, (codes, row, is_last) in enumerate(zip(sub_codes, sub_rows, sub_last, strict=True)):
            ekey = (
                tuple(row.flow_cache["conformer_cnn_cache"].shape),
                tuple(row.flow_cache["conformer_att_cache"].shape),
                len(codes),
                is_last,
            )
            encoder_groups.setdefault(ekey, []).append(idx)

        hidden_rows: list[torch.Tensor | None] = [None] * batch_size
        conformer_cnn_rows: list[torch.Tensor | None] = [None] * batch_size
        conformer_att_rows: list[torch.Tensor | None] = [None] * batch_size
        terminal_groups = {k: v for k, v in encoder_groups.items() if k[3] and k[2] >= 2}
        terminal_idxs = [idx for idxs in terminal_groups.values() for idx in idxs]

        def _can_batch_padded_terminal() -> bool:
            if device.type != "cuda" or len(terminal_idxs) < 2 or len(terminal_groups) < 2:
                return False
            if not (
                callable(getattr(flow_backend, "_forward_padded_flow_encoder", None))
                and callable(getattr(flow_backend, "_ensure_relpos_pe", None))
                and callable(getattr(flow_backend, "_upsample_stride", None))
                and flow_backend._upsample_stride() == 2
            ):
                return False
            flow_mod = getattr(flow_backend, "flow", None)
            enc = getattr(flow_mod, "encoder", None)
            encoders = getattr(enc, "encoders", None)
            up_encoders = getattr(enc, "up_encoders", None)
            if encoders is None or up_encoders is None:
                return False
            total_layers = len(encoders) + len(up_encoders)
            ref_att = states[terminal_idxs[0]].flow_cache["conformer_att_cache"]
            ref_cnn = states[terminal_idxs[0]].flow_cache["conformer_cnn_cache"]
            if (
                not isinstance(ref_att, torch.Tensor)
                or not isinstance(ref_cnn, torch.Tensor)
                or ref_att.ndim != 5
                or ref_cnn.ndim != 3
                or ref_att.shape[0] != total_layers
                or ref_att.shape[1] != 1
                or ref_cnn.shape[0] != 1
                or ref_cnn.shape[2] != 6
                or ref_att.device != device
                or ref_cnn.device != device
            ):
                return False
            max_hist = 0
            for i in terminal_idxs:
                att = states[i].flow_cache["conformer_att_cache"]
                cnn = states[i].flow_cache["conformer_cnn_cache"]
                if (
                    att.ndim != 5
                    or cnn.ndim != 3
                    or att.shape[0] != total_layers
                    or att.shape[1] != 1
                    or att.shape[2] != ref_att.shape[2]
                    or att.shape[4] != ref_att.shape[4]
                    or att.shape[3] % 2 != 0
                    or att.dtype != ref_att.dtype
                    or att.device != device
                    or cnn.shape != ref_cnn.shape
                    or cnn.dtype != ref_cnn.dtype
                    or cnn.device != device
                ):
                    return False
                max_hist = max(max_hist, int(att.shape[3]))
            return max_hist > 0

        batched_terminal = _can_batch_padded_terminal()
        groups_to_run = [(k, v) for k, v in encoder_groups.items() if not batched_terminal or k not in terminal_groups]
        copy_outputs = len(groups_to_run) > 1
        with flow_backend._autocast(device):
            term_graphs = getattr(flow_backend, "_minicpmo55_terminal_flow_graphs", None)
            overflow_flow = getattr(flow_backend, "_minicpmo55_overflow_flow_graphs", None)
            if getattr(getattr(flow_backend, "flow", None), "training", False):
                term_graphs = None
                overflow_flow = None
            primary_hist = term_graphs.history if term_graphs is not None else 402

            def _has_overflow_hist(row_idxs: list[int]) -> bool:
                return (
                    bool(row_idxs)
                    and overflow_flow is not None
                    and all(
                        isinstance(states[i].flow_cache.get("conformer_att_cache"), torch.Tensor)
                        and states[i].flow_cache["conformer_att_cache"].ndim >= 4
                        and int(states[i].flow_cache["conformer_att_cache"].shape[3]) > primary_hist
                        for i in row_idxs
                    )
                )

            if batched_terminal:
                graphed_term = (
                    term_graphs.run_ragged(sub_codes, states, terminal_idxs, device=device)
                    if term_graphs is not None
                    else None
                )
                if graphed_term is None and overflow_flow is not None and _has_overflow_hist(terminal_idxs):
                    graphed_term = overflow_flow.run_ragged(sub_codes, states, terminal_idxs, device=device)
                if graphed_term is not None:
                    for row_idx, h_row in zip(terminal_idxs, graphed_term, strict=True):
                        hidden_rows[row_idx] = h_row
                else:
                    split = len(flow_backend.flow.encoder.encoders)
                    term_caches = [states[i].flow_cache["conformer_att_cache"] for i in terminal_idxs]
                    history = max(int(c.shape[3]) for c in term_caches)
                    lengths = [len(sub_codes[i]) for i in terminal_idxs]
                    width = max(lengths)
                    offsets = [history - int(c.shape[3]) for c in term_caches]
                    h2d_ring = _get_h2d_ring(flow_backend)
                    padded_tokens = h2d_ring.copy_rows_to_device(
                        [sub_codes[row_idx] for row_idx in terminal_idxs], device, cols=width, zero_pad=True
                    )
                    convolution = torch.cat([states[i].flow_cache["conformer_cnn_cache"] for i in terminal_idxs])
                    low = torch.cat(
                        [
                            F.pad(c[:split, :, :, : c.shape[3] // 2], (0, 0, o // 2, 0))
                            for c, o in zip(term_caches, offsets, strict=True)
                        ],
                        dim=1,
                    )
                    high = torch.cat(
                        [F.pad(c[split:], (0, 0, o, 0)) for c, o in zip(term_caches, offsets, strict=True)],
                        dim=1,
                    )
                    ref_c = term_caches[0]
                    probe = ref_c.new_empty((ref_c.shape[0], 1, ref_c.shape[2], history, ref_c.shape[4]))
                    flow_backend._ensure_relpos_pe(padded_tokens, probe)
                    lengths_t, offsets_t = h2d_ring.copy_rows_to_device([lengths, offsets], device)
                    term_hidden = flow_backend._forward_padded_flow_encoder(
                        padded_tokens,
                        convolution,
                        low,
                        high,
                        lengths_t,
                        lengths_t,
                        offsets_t,
                        terminal_only=True,
                    )
                    for gi, row_idx in enumerate(terminal_idxs):
                        hidden_rows[row_idx] = term_hidden[gi : gi + 1, : lengths[gi] * 2]

            nonfinal_groups = [(k, v) for k, v in groups_to_run if not k[3]]
            nonfinal_idxs = [idx for _, idxs in nonfinal_groups for idx in idxs]
            if len(nonfinal_groups) >= 2 and nonfinal_idxs and (term_graphs is not None or overflow_flow is not None):
                lookahead = int(getattr(getattr(flow_backend, "flow", None), "pre_lookahead_len", 3))
                graphed_nf = (
                    term_graphs.run_nonfinal_ragged(
                        sub_codes, states, nonfinal_idxs, lookahead=lookahead, device=device
                    )
                    if term_graphs is not None
                    else None
                )
                if graphed_nf is None and overflow_flow is not None and _has_overflow_hist(nonfinal_idxs):
                    graphed_nf = overflow_flow.run_nonfinal_ragged(
                        sub_codes, states, nonfinal_idxs, lookahead=lookahead, device=device
                    )
                if graphed_nf is not None:
                    for row_idx, (h_row, c_cnn, c_att) in zip(nonfinal_idxs, graphed_nf, strict=True):
                        hidden_rows[row_idx] = h_row
                        conformer_cnn_rows[row_idx] = c_cnn
                        conformer_att_rows[row_idx] = c_att
                    groups_to_run = [(k, v) for k, v in groups_to_run if k[3]]

            for (*_, is_last), idxs in groups_to_run:
                g_codes = [sub_codes[i] for i in idxs]
                g_states = [states[i] for i in idxs]
                g_tokens = _get_h2d_ring(flow_backend).copy_rows_to_device(g_codes, device)
                graphed = None if is_last else flow_backend._graph_encode(g_tokens, g_states, copy_outputs)
                if is_last and g_tokens.shape[1] >= 2 and (term_graphs is not None or overflow_flow is not None):
                    term_h = (
                        term_graphs.run_homogeneous(g_tokens, g_states, min_count=1)
                        if term_graphs is not None
                        else None
                    )
                    if term_h is None and overflow_flow is not None and _has_overflow_hist(idxs):
                        term_h = overflow_flow.run_homogeneous(g_tokens, g_states, min_count=1)
                    if term_h is not None:
                        for gi, row_idx in enumerate(idxs):
                            hidden_rows[row_idx] = term_h[gi : gi + 1]
                        continue
                if graphed is None and not is_last and (term_graphs is not None or overflow_flow is not None):
                    lookahead = int(getattr(getattr(flow_backend, "flow", None), "pre_lookahead_len", 3))
                    graphed_nf = (
                        term_graphs.run_nonfinal_ragged(
                            g_tokens, g_states, list(range(len(idxs))), lookahead=lookahead, device=device
                        )
                        if term_graphs is not None
                        else None
                    )
                    if graphed_nf is None and overflow_flow is not None and _has_overflow_hist(idxs):
                        graphed_nf = overflow_flow.run_nonfinal_ragged(
                            g_tokens, g_states, list(range(len(idxs))), lookahead=lookahead, device=device
                        )
                    if graphed_nf is not None:
                        for row_idx, (h_row, c_cnn, c_att) in zip(idxs, graphed_nf, strict=True):
                            hidden_rows[row_idx] = h_row
                            conformer_cnn_rows[row_idx] = c_cnn
                            conformer_att_rows[row_idx] = c_att
                        continue
                if graphed is None:
                    graphed = flow_backend._encode_chunk(
                        g_tokens,
                        last_chunk=is_last,
                        cnn_cache=torch.cat([s.flow_cache["conformer_cnn_cache"] for s in g_states]),
                        att_cache=torch.cat([s.flow_cache["conformer_att_cache"] for s in g_states], dim=1),
                        precaptured_checked=True,
                    )
                hidden, conformer_cnn, conformer_att = graphed
                for gi, row_idx in enumerate(idxs):
                    hidden_rows[row_idx] = hidden[gi : gi + 1]
                    conformer_cnn_rows[row_idx] = conformer_cnn[gi : gi + 1]
                    conformer_att_rows[row_idx] = conformer_att[:, gi : gi + 1]

            resolved_hidden = [h for h in hidden_rows if h is not None]
            assert len(resolved_hidden) == batch_size
            hidden_lengths = [int(h.shape[1]) for h in resolved_hidden]
            padded_hidden = _pad_hidden_rows(resolved_hidden, hidden_lengths)

            batch_features = (
                sub_rows[0].features if len({r.prompt_key for r in sub_rows}) == 1 else [r.features for r in sub_rows]
            )
            prompt_lengths, projected_speakers = flow_backend._batch_conditioning(batch_features, batch_size)
            flow_cache = flow_backend._stack_flow_cache(states, include_conformer=False)
            est_att_cache = [s.flow_cache["estimator_att_cache"] for s in states]
            overflow_discard = (
                sub_last
                if any(sub_last)
                and callable(getattr(flow_backend, "_overflows_slot_pool", None))
                and flow_backend._overflows_slot_pool(est_att_cache, hidden_lengths)
                else None
            )
            chunk_mel, estimator_cnn, estimator_att = flow_backend._decode_cfm(
                padded_hidden.transpose(1, 2).contiguous(),
                projected_speakers,
                None,
                cnn_cache=flow_cache["estimator_cnn_cache"],
                att_cache=est_att_cache,
                valid_lengths=hidden_lengths,
                att_keep=(max(prompt_lengths), flow_backend._flow_cache_suffix),
                prompt_lengths=prompt_lengths,
                discard_att_rows=overflow_discard,
            )

        assert isinstance(estimator_att, list)
        ecnn_det = estimator_cnn.detach()
        ecnn_rows = (
            ecnn_det.unflatten(2, (2, batch_size))
            if ecnn_det.ndim >= 3 and int(ecnn_det.shape[2]) == 2 * batch_size
            else None
        )
        row_mels: list[torch.Tensor] = []
        next_flow: list[dict[str, Any]] = []
        for idx in range(batch_size):
            row_mels.append(chunk_mel[idx : idx + 1, :, : hidden_lengths[idx]])
            if sub_last[idx]:
                next_flow.append(sub_rows[idx].flow_cache)
                continue
            c_cnn = conformer_cnn_rows[idx]
            c_att = conformer_att_rows[idx]
            assert c_cnn is not None and c_att is not None
            row_est_att = _trim_streaming_cache(
                estimator_att[idx], prompt_lengths[idx], flow_backend._flow_cache_suffix
            )
            trimmed_att = flow_backend._trim_conformer_cache(c_att, prompt_lengths[idx])
            owned_att = trimmed_att.clone() if trimmed_att is c_att else trimmed_att
            next_flow.append(
                {
                    "conformer_cnn_cache": c_cnn.detach().clone(),
                    "conformer_att_cache": owned_att.detach(),
                    "estimator_cnn_cache": (
                        ecnn_rows[:, :, :, idx]
                        if ecnn_rows is not None
                        else torch.cat(
                            (
                                ecnn_det[:, :, idx : idx + 1],
                                ecnn_det[:, :, batch_size + idx : batch_size + idx + 1],
                            ),
                            dim=2,
                        )
                    ),
                    "estimator_att_cache": row_est_att,
                }
            )
        return row_mels, next_flow

    @staticmethod
    def _isolate_flow_cache(decoder) -> None:
        """Keep a later stream from overwriting this turn's flow history."""
        solver = getattr(decoder.flow, "decoder", None)
        for kind in ("cnn", "att"):
            key = f"estimator_{kind}_cache"
            value = decoder.stream_cache.get(key)
            scratch = getattr(solver, f"{kind}_cache_buffer", None)
            if (
                value is not None
                and scratch is not None
                and value.untyped_storage().data_ptr() == scratch.untyped_storage().data_ptr()
            ):
                decoder.stream_cache[key] = value.clone(memory_format=torch.contiguous_format)

    def _render(
        self,
        decoder,
        pending: list[int],
        flushed: bool,
        final: bool,
        *,
        unit_frames: int = CODES_PER_SECOND,
    ) -> torch.Tensor:
        lookahead = decoder.flow.pre_lookahead_len
        block = unit_frames + lookahead
        bv = getattr(decoder, "bounded_vocoder", None)
        bv_block_frames = int(getattr(bv, "block_frames", DEFAULT_CAUSAL_HIFT_BLOCK_FRAMES))
        terminal_max = _terminal_single_pass_tokens(lookahead, bv_block_frames)
        terminal_threshold = (
            (terminal_max + 1) if (unit_frames == CODES_PER_SECOND and bv_block_frames >= block * 2) else block
        )
        parts = []
        while len(pending) >= (
            terminal_threshold if final else (block if (flushed or parts) else self._first_flush_min)
        ):
            codes = pending[:block]
            parts.append(decoder.stream(codes, last_chunk=False, return_waveform=True))
            del pending[: len(codes) - lookahead]
        if final:
            if self.silence_prefix and not flushed and not parts and len(pending) < 8:
                pending.extend([SILENCE_CODE] * (8 - len(pending)))
            parts.append(decoder.stream(pending.copy(), last_chunk=True, return_waveform=True))
            pending.clear()
        target = unit_frames * (SAMPLE_RATE // CODES_PER_SECOND)
        if not parts:
            return torch.empty(0, dtype=torch.float32)
        audio = torch.cat([torch.as_tensor(wave, dtype=torch.float32).flatten() for wave in parts])
        if not final and 0 < audio.numel() < target:
            audio = F.pad(audio, (target - audio.numel(), 0))
        return audio


_MINICPMO55_CODE2WAV_DEFAULTS: dict[str, Any] = {
    "token2wav_allow_tf32": False,
    "cfm_float16": False,
    "flow_cuda_relative_sdpa": True,
    "token2wav_setup_cache_size": 64,
    "token2wav_runtime_prompt_cache_size": 64,
    "token2wav_ref_prefetch_setup": True,
    "token2wav_ref_prefetch_max_waiters": 32,
    "token2wav_ref_cpu_prefetch_workers": 4,
}


class MiniCPMO55Code2Wav(MiniCPMO45Code2Wav):
    """Reuse transport, reference audio normalization and epoch handling from 4.5."""

    default_prompt_names = ("ref_audio_en.wav", "ref_audio_zh.wav")
    _token2wav_asset_dir = "token2wav_causal_vocoder"
    _original_hift = True
    _batched_turn = False
    _supports_raw_ref_prompt_cache = True
    _keep_codec_tokens_on_cpu = True
    supports_async_cuda_audio_output = True

    def _extra_config(self) -> dict[str, Any]:
        """Fill unset 5.5 options without masking the legacy TF32 alias or explicit zeros."""
        extra = super()._extra_config()
        for key, default in _MINICPMO55_CODE2WAV_DEFAULTS.items():
            if extra.get(key) is None:
                if key == "token2wav_allow_tf32" and extra.get("code2wav_allow_tf32") is not None:
                    continue
                extra[key] = default
        return extra

    def _prepare_reference(self, audio, sample_rate: int) -> tuple[torch.Tensor, int]:
        if self._batched_turn:
            return super()._prepare_reference(audio, sample_rate)
        wave = torch.as_tensor(audio, dtype=torch.float32, device="cpu")
        if wave.ndim == 2:
            wave = wave.mean(dim=0)
        if wave.ndim != 1:
            raise ValueError("Expected a mono or channels-first reference waveform")
        return wave.contiguous(), sample_rate

    @property
    def _default_prompt_wav(self) -> str:
        base = super()._default_prompt_wav
        if getattr(self, "_prompt_wav_override", None) or Path(base).is_file():
            return base
        zh_default = Path(self.model_path) / "assets" / "ref_audio_zh.wav"
        if zh_default.is_file():
            return str(zh_default)
        return base

    def _build_backend(self) -> None:
        if self.backend is None:
            self._batched_turn = self.vllm_config.model_config.session_mode == "turn"
            if self._batched_turn:
                super()._build_backend()
                return
            self.model_path = _resolve_model_dir(self.model_path, self._model_revision)
            if Path(self._default_prompt_wav).name == "ref_audio_zh.wav":
                self._default_prompt_id = "ref_audio_zh"
            self._default_prompt_missing = not Path(self._default_prompt_wav).is_file()
            extra = self._extra_config()
            add_cfg = getattr(self.vllm_config, "additional_config", None) or {}
            max_seqs = int(getattr(getattr(self.vllm_config, "scheduler_config", None), "max_num_seqs", 16) or 16)
            max_graph_batch = int(extra.get("cfm_max_graph_batch", min(_MAX_AUX_GRAPH_BATCH, max(1, max_seqs))))
            att_slots = int(extra.get("cfm_att_slots", max(max_seqs + 8, max_graph_batch + 2)))
            early_first_tokens = int(
                add_cfg.get("tts_early_first_packet_tokens", extra.get("tts_early_first_packet_tokens", 0)) or 0
            )
            self.backend = CausalVocoder(
                Path(self.model_path) / "assets" / "token2wav_causal_vocoder",
                silence_prefix=bool(add_cfg.get("tts_silence_prefix", True)),
                flow_steps=int(add_cfg.get("tts_flow_steps", 10)),
                flow_fp16=bool(add_cfg.get("tts_flow_fp16", False)),
                cache_setup=bool(add_cfg.get("tts_cache_setup", False)),
                cuda_graphs=bool(add_cfg.get("tts_causal_cuda_graphs", False)),
                hift_fp16=bool(add_cfg.get("tts_hift_fp16", False)),
                warmup_variable_chunks=bool(add_cfg.get("tts_warmup_variable_chunks", False)),
                stream_block_frames=int(
                    extra.get("codec_first_chunk_frames", extra.get("codec_chunk_frames", CODES_PER_SECOND))
                ),
                first_flush_min=int(add_cfg.get("tts_first_flush_min", FIRST_FLUSH_MIN)),
                cfm_float16=read_bool_flag(extra, "cfm_float16", False),
                causal_hift_fp32_f0=read_bool_flag(extra, "causal_hift_fp32_f0", True),
                causal_hift_cuda_graph=read_bool_flag(extra, "causal_hift_cuda_graph", True),
                causal_hift_block_frames=int(extra.get("causal_hift_block_frames", DEFAULT_CAUSAL_HIFT_BLOCK_FRAMES)),
                setup_cache_size=int(getattr(self, "_setup_cache_size", 32)),
                max_graph_batch=max_graph_batch,
                att_slots=att_slots,
                early_first_packet=early_first_tokens > 0,
                flow_cuda_relative_sdpa=read_bool_flag(extra, "flow_cuda_relative_sdpa", True),
                connector_config={
                    **(getattr(self, "_connector_config", None) or {}),
                    "tts_early_first_packet_tokens": early_first_tokens,
                },
            )
            flow_backend = getattr(self.backend, "_flow_backend", None)
            self._ref_prefetch_enabled = (
                bool(getattr(self, "_ref_prefetch_enabled", False)) and flow_backend is not None
            )
            if not callable(getattr(getattr(flow_backend, "_token2wav", None), "_prepare_prompt_cpu", None)):
                self._ref_cpu_prefetch_workers = 0
            # 4.5's HiFT precapture sweep does not apply to 5.5's CausalHiFT;
            # 5.5 warms its Flow + CausalHiFT graphs via capture_auxiliary_graphs().
            self._precapture_pending = False

    def capture_auxiliary_graphs(self) -> None:
        """Warm the default prompt, Flow and CausalHiFT for the supported batch sizes."""
        if self.backend is None or getattr(self.backend, "_flow_backend", None) is None:
            return
        flow_backend = self.backend._flow_backend
        if getattr(flow_backend, "_minicpmo55_terminal_flow_graphs", None) is not None:
            flow_backend._minicpmo55_terminal_flow_graphs = None
        if getattr(flow_backend, "_minicpmo55_overflow_flow_graphs", None) is not None:
            flow_backend._minicpmo55_overflow_flow_graphs = None
        term_flow = None
        overflow_flow = None
        if self._default_prompt_missing:
            return
        raw_wav = self._default_prompt_wav
        if not raw_wav or not Path(raw_wav).is_file():
            return
        hift_wrapper = getattr(getattr(self.backend, "decoder", None), "hift", None)
        hift_graph = getattr(hift_wrapper, "decode", None) if hift_wrapper is not None else None
        is_hift_graph = isinstance(hift_graph, _CausalHiFTDecodeGraphWrapper)
        f0_graph = getattr(hift_wrapper, "_raw_fp32_f0_predictor", None) if hift_wrapper is not None else None
        is_f0_graph = isinstance(f0_graph, _F0PredictorGraphWrapper)
        source_graph = getattr(hift_wrapper, "_source_graph_wrapper", None) if hift_wrapper is not None else None
        is_source_graph = isinstance(source_graph, _FastBvSourceGraphWrapper)
        if is_hift_graph:
            was_precapturing = hift_graph._precapturing
            hift_graph._precapturing = True
        if is_f0_graph:
            was_f0_precapturing = f0_graph._precapturing
            f0_graph._precapturing = True
        if is_source_graph:
            was_src_precapturing = source_graph._precapturing
            source_graph._precapturing = True
        try:
            with torch.inference_mode(), _stage_matmul_policy(self._tf32_mode):
                prompt_wav, prompt_id = self._normalized_default_prompt()
                features = self.backend.prepare_prompt(prompt_id, prompt_wav)
                if features is not None:
                    extra_features = []
                    if raw_wav != prompt_wav:
                        try:
                            raw_features = self.backend.prepare_prompt(self._default_prompt_id, raw_wav)
                        except (OSError, ValueError):
                            logger.warning("Skipping unreadable raw prompt during encoder warmup", exc_info=True)
                        else:
                            if raw_features is not None and raw_features.mels.shape[1] != features.mels.shape[1]:
                                extra_features.append(raw_features)
                    # Warm the shipped default prompt under its runtime-ref content hash
                    # so the first live session sending assets/ref_audio_zh.wav hits both
                    # _prompt_features and _setup_cache in ~0.02 ms instead of ~176 ms (0-ULP).
                    rt_features = None
                    try:
                        raw_wave, raw_sr = _read_reference_wav(raw_wav)
                        raw_tensor = torch.from_numpy(np.ascontiguousarray(raw_wave, dtype=np.float32))
                        _, rt_entry = self._materialize_runtime_prompt(raw_tensor, raw_sr)
                        rt_features = self.backend.prepare_prompt(rt_entry.cache_id, rt_entry.path)
                    except Exception:
                        logger.debug("Skipping runtime-ref default prompt warmup", exc_info=True)
                    else:
                        if (
                            rt_features is not None
                            and rt_features.mels.shape[1] != features.mels.shape[1]
                            and all(ef.mels.shape[1] != rt_features.mels.shape[1] for ef in extra_features)
                        ):
                            extra_features.append(rt_features)
                    flow_backend.setup_batch(features, 1)
                    wrapper = getattr(flow_backend, "_whole_euler_graph_wrapper", None)
                    if wrapper is not None and wrapper.enabled:
                        # The arena captures every offset for the narrowest width first.
                        # Keep the steady bucket when slots are unavailable or the grid won't fit.
                        keep = (int(features.mels.shape[1]), flow_backend._flow_cache_suffix)
                        n_batches = len(wrapper._graph_batches())
                        room = wrapper.max_graphs - len(wrapper._cache) - len(wrapper._slot_graphs)
                        if wrapper._ensure_slot_pool(keep) is None:
                            wrapper.query_widths = tuple(
                                w for w in wrapper.query_widths if w not in _COMPACT_QUERY_BUCKETS
                            )
                        else:
                            for drop_w in reversed(_COMPACT_QUERY_BUCKETS):
                                if n_batches * len(wrapper.query_widths) <= room:
                                    break
                                wrapper.query_widths = tuple(w for w in wrapper.query_widths if w != drop_w)
                    flow_backend.precapture_whole_euler(features)
                    if rt_features is not None:
                        flow_backend.setup_batch(rt_features, 1)
                    precapture_overflow = getattr(flow_backend, "precapture_overflow_step_graphs", None)
                    lookahead = int(getattr(self.backend.decoder.flow, "pre_lookahead_len", 3))
                    bv_block_frames = int(
                        getattr(
                            getattr(self.backend.decoder, "bounded_vocoder", None),
                            "block_frames",
                            DEFAULT_CAUSAL_HIFT_BLOCK_FRAMES,
                        )
                    )
                    max_term_tokens = _terminal_single_pass_tokens(lookahead, bv_block_frames)
                    max_term_mel = max_term_tokens * 2
                    max_encoder_tokens = max(max_term_tokens, CODES_PER_SECOND + lookahead)
                    overflow_query_cap = _terminal_overflow_query_cap(max_term_mel)
                    try:
                        overflow_batches = tuple(b for b in (2, 1) if b <= self.backend._max_graph_batch)
                        if overflow_batches and callable(precapture_overflow):
                            precapture_overflow(features, batch_sizes=overflow_batches)
                            if (
                                CODES_PER_SECOND * 2 < max_term_mel
                                and overflow_query_cap < _OVERFLOW_FLOW_HISTORY
                                and 1 in overflow_batches
                            ):
                                precapture_overflow(
                                    features,
                                    batch_sizes=(1,),
                                    query_frames=max_term_mel,
                                    cached_frames=_OVERFLOW_FLOW_HISTORY - overflow_query_cap,
                                )
                    except torch.OutOfMemoryError:
                        logger.info("Skipping overflow split-KV step graph precapture after OOM")
                    if callable(getattr(flow_backend, "_ensure_relpos_pe", None)):
                        pe_dev = features.mels.device
                        flow_backend._ensure_relpos_pe(
                            torch.zeros((1, max_encoder_tokens), dtype=torch.long, device=pe_dev),
                            torch.empty((1, 1, 1, _OVERFLOW_FLOW_HISTORY, 1), device=pe_dev),
                        )
                    flow_backend.precapture_chunk_encoder(
                        features,
                        setup_batch_limit=1,
                        extra_features=extra_features,
                        onset_token_widths=self.backend._encoder_onsets,
                        onset_unit_width=self.backend._first_unit_width if self.backend.early_first_packet else None,
                        b1_onset_token_widths=self.backend._b1_encoder_onsets,
                        b1_tail_token_widths=tuple(range(1, min(18, max_term_tokens) + 1)),
                    )
                # Warm 3 non-final 25-token duplex chunks (first adds 3 silence prefix = 28,
                # subsequent keep 3 lookahead + 25 = 28) across native batches so onset,
                # steady-state, and slot-pool Flow + CausalHiFT CUDA graphs are captured before
                # the first live request arrives.
                max_gb = self.backend._max_graph_batch
                cap_b = min(max_gb, _MAX_AUX_GRAPH_BATCH)
                warmup_batches = sorted({b for b in (1, 2, 4, 8, 16, cap_b, max_gb) if b <= max_gb})
                dummy_tokens = torch.full((CODES_PER_SECOND,), SILENCE_CODE, dtype=torch.int32)
                states: list[_TurnState | None] = []
                single_only = None
                for batch_size in warmup_batches:
                    states = [None] * batch_size
                    for seq in range(3):
                        batch_items = [
                            _WorkItem(
                                output_index=idx,
                                request_id=f"__warmup_{batch_size}_{idx}__",
                                state_id=f"__warmup_{batch_size}_{idx}__",
                                tokens=dummy_tokens,
                                last_chunk=False,
                                prompt_cache_id=prompt_id,
                                prompt_wav=prompt_wav,
                                runtime_prompt_key=None,
                                previous=(
                                    _RequestState(0, seq - 1, prompt_id, prompt_wav, states[idx])
                                    if states[idx] is not None
                                    else None
                                ),
                                duplex_epoch=0,
                                duplex_turn_id=0,
                                segment_text_utf8=b"",
                                tts_is_last_chunk=False,
                                cache_epoch=0,
                                chunk_seq=seq,
                                segment_end=False,
                                turn_end=False,
                                text_without_audio=False,
                                has_payload=True,
                            )
                            for idx in range(batch_size)
                        ]
                        states = [st for _, st in self.backend.decode_batch(batch_items)]
                    # Also warm 1 terminal chunk (last_chunk=True) per batch size so the first
                    # live turn-end flush does not pay a cold CUDA-graph capture stall.
                    if batch_size == 1:
                        term_item = _WorkItem(
                            output_index=0,
                            request_id="__warmup_term__",
                            state_id="__warmup_term__",
                            tokens=dummy_tokens[:12],
                            last_chunk=True,
                            prompt_cache_id=prompt_id,
                            prompt_wav=prompt_wav,
                            runtime_prompt_key=None,
                            previous=_RequestState(0, 2, prompt_id, prompt_wav, states[0]),
                            duplex_epoch=0,
                            duplex_turn_id=0,
                            segment_text_utf8=b"",
                            tts_is_last_chunk=True,
                            cache_epoch=0,
                            chunk_seq=3,
                            segment_end=True,
                            turn_end=True,
                            text_without_audio=False,
                            has_payload=True,
                        )
                        self.backend.decode_batch([term_item])
                        del term_item
                        short_onset = replace(
                            batch_items[0],
                            request_id="__warmup_short_onset__",
                            state_id="__warmup_short_onset__",
                            tokens=dummy_tokens[:11],
                            previous=None,
                            chunk_seq=0,
                        )
                        short_result = self.backend.decode_batch([short_onset])
                        short_st = short_result[0][1] if short_result else None
                        if is_hift_graph and short_st is not None and short_st.flushed:
                            # With the silence prefix, this seeds the 69-frame HiFT input before batch expansion.
                            short_cont = replace(
                                short_onset,
                                tokens=dummy_tokens,
                                previous=_RequestState(0, 0, prompt_id, prompt_wav, short_st),
                                chunk_seq=1,
                            )
                            # _batched_vocode_nonfinal falls back to serial for multi-block mels.
                            split = self.backend.decoder.bounded_vocoder.block_frames < CODES_PER_SECOND * 2
                            prior_keys = set(hift_graph._graphs) if split else None
                            self.backend.decode_batch([short_cont])
                            if prior_keys is not None:
                                single_only = hift_graph._graphs.keys() - prior_keys
                            del short_cont
                        del short_result, short_st
                        if self.backend.early_first_packet:
                            # Warm early-onset B=1 (7 and 8 real -> 10/11 with silence prefix,
                            # plus 18/17 remainder) so CausalHiFT graphs for partial Unit 1
                            # packets are captured at startup with zero live capture stalls.
                            for first_n in (7, 8):
                                early_p1 = _WorkItem(
                                    output_index=0,
                                    request_id=f"__warmup_early_{first_n}__",
                                    state_id=f"__warmup_early_{first_n}__",
                                    tokens=dummy_tokens[:first_n],
                                    last_chunk=False,
                                    prompt_cache_id=prompt_id,
                                    prompt_wav=prompt_wav,
                                    runtime_prompt_key=None,
                                    previous=None,
                                    duplex_epoch=0,
                                    duplex_turn_id=0,
                                    segment_text_utf8=b"",
                                    tts_is_last_chunk=False,
                                    cache_epoch=0,
                                    chunk_seq=0,
                                    segment_end=False,
                                    turn_end=False,
                                    text_without_audio=False,
                                    has_payload=True,
                                )
                                early_st = self.backend.decode_batch([early_p1])[0][1]
                                early_p2 = _WorkItem(
                                    output_index=0,
                                    request_id=f"__warmup_early_{first_n}__",
                                    state_id=f"__warmup_early_{first_n}__",
                                    tokens=dummy_tokens[: CODES_PER_SECOND - first_n],
                                    last_chunk=False,
                                    prompt_cache_id=prompt_id,
                                    prompt_wav=prompt_wav,
                                    runtime_prompt_key=None,
                                    previous=_RequestState(0, 0, prompt_id, prompt_wav, early_st),
                                    duplex_epoch=0,
                                    duplex_turn_id=0,
                                    segment_text_utf8=b"",
                                    tts_is_last_chunk=True,
                                    cache_epoch=0,
                                    chunk_seq=1,
                                    segment_end=True,
                                    turn_end=False,
                                    text_without_audio=False,
                                    has_payload=True,
                                )
                                self.backend.decode_batch([early_p2])
                                del early_st, early_p2
                if is_hift_graph and self.backend._max_graph_batch > 1:
                    hift_graph.precapture_batches(
                        next(hift_wrapper.parameters()).device, self.backend._max_graph_batch, single_only=single_only
                    )
                # Precapture B=1 terminal CausalHiFT graphs (covering both the internal
                # finalize=False prefix pass and finalize=True tail flush inside
                # BoundedVocoder.stream) in the shared pool across all even terminal mel
                # widths so live turn-end flushes run ~5.3x faster with 0/N PCM16 diff.
                if is_hift_graph and states and states[0] is not None:
                    bv = self.backend.decoder.bounded_vocoder
                    hift_dev = next(hift_wrapper.parameters()).device
                    lookahead = int(self.backend.decoder.flow.pre_lookahead_len)
                    max_mel = _terminal_single_pass_tokens(lookahead, int(bv.block_frames)) * 2
                    src_cache_len = int(self.backend.decoder.source_cache_len)
                    hop_s = int(self.backend.decoder.hop_samples)
                    notch = self.backend.decoder.prefix_wave_notch
                    steady_hift_cache = states[0].hift_cache
                    for n_mel in (0, *range(2, max_mel + 1, 2)):
                        if len(hift_graph._graphs) >= hift_graph._max_graphs:
                            break
                        mel_in = torch.zeros((1, 80, n_mel), device=hift_dev, dtype=torch.float32)
                        _ = _vocode_single(
                            bv,
                            mel_in,
                            _copy_vocoder_cache(steady_hift_cache),
                            last_chunk=True,
                            source_cache_len=src_cache_len,
                            hop_samples=hop_s,
                            prefix_wave_notch=notch,
                        )
                    uses_two_step_final = _supports_two_step_final(bv)
                    if uses_two_step_final and cap_b > 1:
                        steady_final_keys = [
                            k
                            for k in hift_graph._graphs
                            if k[0][0] == 1 and k[1][0] == 1 and k[4] is True and k[5] == hift_dev.index
                        ]
                        final_batches = _hift_batches(cap_b, dense=True)
                        for k in steady_final_keys:
                            x_shape, s_shape, x_dtype, s_dtype, _, _ = k[:6]
                            tail = k[6:]
                            for b in final_batches:
                                if len(hift_graph._graphs) >= hift_graph._max_graphs:
                                    break
                                if (
                                    (b, *x_shape[1:]),
                                    (b, *s_shape[1:]),
                                    x_dtype,
                                    s_dtype,
                                    True,
                                    hift_dev.index,
                                    *tail,
                                ) in hift_graph._graphs:
                                    continue
                                hift_graph(
                                    torch.zeros((b, *x_shape[1:]), device=hift_dev, dtype=x_dtype),
                                    torch.zeros((b, *s_shape[1:]), device=hift_dev, dtype=s_dtype),
                                    finalize=True,
                                )
                        hift_graph.precapture_nonfinal(
                            bv, hift_dev, max_mel=max_mel, max_batch=cap_b, single_only=single_only
                        )
                    # Multi-lane B=1 terminal pools are only needed when the vocoder cannot
                    # run single-stream 2-step batched finalization (e.g., custom decoder).
                    terminal_lanes = 1 if uses_two_step_final else min(8, max(1, self.backend._max_graph_batch))
                    if terminal_lanes > 1:
                        steady_b1_keys = [
                            k for k in hift_graph._graphs if k[0][0] == 1 and k[1][0] == 1 and k[5] == hift_dev.index
                        ]
                        hift_graph.precapture_terminal_lanes(hift_dev, steady_b1_keys, num_lanes=terminal_lanes)
                    # Also cover single-chunk turns (previous=None, >=8 codes = 16 mel frames),
                    # both terminal (last_chunk=True) and non-final first-chunk onset widths
                    # (last_chunk=False) to avoid eager CausalHiFT stalls.
                    onset_nf_before = set(hift_graph._graphs)
                    # Non-final Flow emits at most 25 codes. Wider or split
                    # blocks cannot be batched by _vocode_process_shape.
                    onset_max = min(CODES_PER_SECOND * 2, bv.block_frames)
                    for n_mel in range(2 * max(2, FIRST_FLUSH_MIN - lookahead), onset_max + 1, 2):
                        if len(hift_graph._graphs) >= hift_graph._max_graphs:
                            break
                        mel_in = torch.zeros((1, 80, n_mel), device=hift_dev, dtype=torch.float32)
                        _ = _vocode_single(
                            bv,
                            mel_in,
                            _new_bounded_vocoder_cache(bv),
                            last_chunk=False,
                            source_cache_len=src_cache_len,
                            hop_samples=hop_s,
                            prefix_wave_notch=notch,
                        )
                    onset_batches = _hift_batches(cap_b, dense=False) if cap_b >= 4 else ()
                    if onset_batches:
                        for k in sorted(set(hift_graph._graphs) - onset_nf_before - (single_only or set())):
                            x_shape, s_shape, x_dtype, s_dtype, is_final, dev_i = k[:6]
                            tail = k[6:]
                            if is_final or dev_i != hift_dev.index or x_shape[0] != 1 or s_shape[0] != 1:
                                continue
                            for b in onset_batches:
                                if len(hift_graph._graphs) >= hift_graph._max_graphs:
                                    break
                                cand = ((b, *x_shape[1:]), (b, *s_shape[1:]), x_dtype, s_dtype, False, dev_i, *tail)
                                if cand not in hift_graph._graphs:
                                    hift_graph(
                                        torch.zeros(cand[0], device=hift_dev, dtype=x_dtype),
                                        torch.zeros(cand[1], device=hift_dev, dtype=s_dtype),
                                        finalize=False,
                                    )
                    for n_mel in range(16, max_mel + 1, 2):
                        if len(hift_graph._graphs) >= hift_graph._max_graphs:
                            break
                        mel_in = torch.zeros((1, 80, n_mel), device=hift_dev, dtype=torch.float32)
                        _ = _vocode_single(
                            bv,
                            mel_in,
                            _new_bounded_vocoder_cache(bv),
                            last_chunk=True,
                            source_cache_len=src_cache_len,
                            hop_samples=hop_s,
                            prefix_wave_notch=notch,
                        )
                    if is_f0_graph and cap_b > 1:
                        f0_graph.precapture_batches(hift_dev, cap_b)
                if states and getattr(states[0], "flow_cache", None):
                    steady_flow = states[0].flow_cache
                    term_cnn = steady_flow.get("conformer_cnn_cache")
                    term_att = steady_flow.get("conformer_att_cache")
                    lookahead = int(self.backend.decoder.flow.pre_lookahead_len)
                    nonfinal_width = CODES_PER_SECOND + lookahead
                    bv_block_frames = int(
                        getattr(
                            getattr(self.backend.decoder, "bounded_vocoder", None),
                            "block_frames",
                            DEFAULT_CAUSAL_HIFT_BLOCK_FRAMES,
                        )
                    )
                    term_width = _terminal_single_pass_tokens(lookahead, bv_block_frames)
                    if (
                        isinstance(term_cnn, torch.Tensor)
                        and isinstance(term_att, torch.Tensor)
                        and term_att.is_cuda
                        and term_cnn.device == term_att.device
                        and torch.version.hip is None
                        and cap_b >= 2
                        and not getattr(flow_backend.flow, "training", False)
                        and callable(getattr(flow_backend, "_forward_padded_flow_encoder", None))
                        and callable(getattr(flow_backend, "_ensure_relpos_pe", None))
                        and callable(getattr(flow_backend, "_encoder_position_tables", None))
                        and callable(getattr(flow_backend, "_upsample_stride", None))
                        and flow_backend._upsample_stride() == 2
                        and term_cnn.ndim == 3
                        and term_cnn.shape[-1] == 6
                        and term_att.ndim == 5
                        and term_att.shape[3] > 0
                        and term_att.shape[3] % 2 == 0
                    ):
                        term_hist = int(term_att.shape[3])
                        mid_w = min(18, term_width)
                        term_rows = [b for b in warmup_batches if b <= cap_b]
                        specs = sorted({(r, w) for r in term_rows for w in (mid_w, term_width)})
                        # Keep FP32 nonfinal shapes stable: padded encoder differences carry into later chunks.
                        nf_rows = term_rows if self._tf32_mode != "off" else [r for r in (1, 2, 4, 8) if r <= cap_b]
                        layer = getattr(flow_backend.flow.encoder, "pre_lookahead_layer", None)
                        nonfinal_specs = (
                            [(r, nonfinal_width) for r in nf_rows]
                            if getattr(layer, "pre_lookahead_len", None) == lookahead
                            else []
                        )
                        try:
                            probe_tok = torch.zeros(
                                (1, max(term_width, nonfinal_width)), dtype=torch.long, device=term_att.device
                            )
                            flow_backend._ensure_relpos_pe(probe_tok, term_att)
                            with flow_backend._autocast(term_att.device):
                                term_flow = _SharedTerminalFlowGraphs(
                                    flow_backend._forward_padded_flow_encoder,
                                    cnn=term_cnn,
                                    att=term_att,
                                    split=len(flow_backend.flow.encoder.encoders),
                                    specs=specs,
                                    history=term_hist,
                                    position_tables=flow_backend._encoder_position_tables,
                                    nonfinal_specs=nonfinal_specs,
                                    lookahead=lookahead,
                                )
                        except torch.OutOfMemoryError:
                            term_flow = None
                            logger.info(
                                "Insufficient memory for shared 5.5 FlowEncoder graphs %s / %s", specs, nonfinal_specs
                            )
                        if term_flow is not None and _OVERFLOW_FLOW_HISTORY > term_hist:
                            ov_rows = [r for r in (1, 2) if r <= cap_b]
                            ov_specs = sorted({(r, w) for r in ov_rows for w in (mid_w, term_width)})
                            ov_nf = [(r, nonfinal_width) for r in ov_rows] if nonfinal_specs else []
                            if ov_specs:
                                try:
                                    with flow_backend._autocast(term_att.device):
                                        overflow_flow = _SharedTerminalFlowGraphs(
                                            flow_backend._forward_padded_flow_encoder,
                                            cnn=term_cnn,
                                            att=term_att,
                                            split=len(flow_backend.flow.encoder.encoders),
                                            specs=ov_specs,
                                            history=_OVERFLOW_FLOW_HISTORY,
                                            position_tables=flow_backend._encoder_position_tables,
                                            nonfinal_specs=ov_nf,
                                            lookahead=lookahead,
                                        )
                                except torch.OutOfMemoryError:
                                    overflow_flow = None
                                    logger.info(
                                        "Insufficient memory for overflow 5.5 FlowEncoder graphs %s / %s",
                                        ov_specs,
                                        ov_nf,
                                    )
                we = getattr(flow_backend, "_whole_euler_graph_wrapper", None)
                if we is not None and callable(getattr(we, "precapture_full_pool_fallbacks", None)):
                    we.precapture_full_pool_fallbacks()
                # Pre-warm Stage 2 FlowEncoder H2D rings and harmonic-source offset
                # DeviceStager so live serving incurs zero cudaHostAlloc sync stalls.
                prewarm_dev = next(hift_wrapper.parameters()).device if hift_wrapper is not None else None
                if prewarm_dev is not None and prewarm_dev.type == "cuda" and torch.version.hip is None:
                    _get_h2d_ring(self.backend).prewarm(prewarm_dev)
                    _get_h2d_ring(flow_backend).prewarm(prewarm_dev)
                    hift_model = getattr(getattr(self.backend.decoder, "bounded_vocoder", None), "model", None)
                    for target_obj, attr_name in (
                        (hift_model, "_harmonic_offset_stager"),
                        (hift_model, "_s1_cache_idx_stager"),
                        (flow_backend, "_cfm_index_stager"),
                    ):
                        if target_obj is None:
                            continue
                        stager = getattr(target_obj, attr_name, None)
                        if not isinstance(stager, DeviceStager):
                            stager = DeviceStager(dtype=torch.int64, slots=32, group=8, capacity=256)
                            try:
                                setattr(target_obj, attr_name, stager)
                            except AttributeError:
                                continue
                        for _ in range(stager._slots):
                            stager([0], prewarm_dev)
                torch.accelerator.synchronize()
            if term_flow is not None:
                flow_backend._minicpmo55_terminal_flow_graphs = term_flow
            if overflow_flow is not None:
                flow_backend._minicpmo55_overflow_flow_graphs = overflow_flow
            logger.info(
                "MiniCPM-o 5.5 Stage 2 precaptured default prompt setup + "
                "Flow & CausalHiFT graphs (batches=%s, hift_graphs=%d, f0_graphs=%d, source_graphs=%d, "
                "terminal_lanes=%d, terminal_flow_graphs=%s, overflow_flow_graphs=%s)",
                warmup_batches,
                len(hift_graph._graphs) if is_hift_graph else 0,
                len(f0_graph._graphs) if is_f0_graph else 0,
                len(source_graph._graphs) if is_source_graph else 0,
                (1 + len(hift_graph._extra_lanes)) if is_hift_graph else 0,
                sorted(term_flow.graphs) if term_flow is not None else [],
                sorted(overflow_flow.graphs) if overflow_flow is not None else [],
            )
        except Exception as exc:
            if getattr(getattr(self.backend._flow_backend, "_chunk_encoder_graph", None), "_failed", False):
                raise
            if isinstance(exc, torch.OutOfMemoryError):
                if is_hift_graph:
                    hift_graph._disable()
                if is_f0_graph:
                    f0_graph._disable()
                if is_source_graph:
                    source_graph._disable()
                logger.warning("Insufficient memory for Stage 2 warmup, skipping auxiliary graphs", exc_info=True)
            else:
                logger.warning("MiniCPM-o 5.5 Stage 2 auxiliary graph warmup skipped", exc_info=True)
        finally:
            if is_hift_graph:
                hift_graph._precapturing = was_precapturing
            if is_f0_graph:
                f0_graph._precapturing = was_f0_precapturing
            if is_source_graph:
                source_graph._precapturing = was_src_precapturing

    def _synthesize(self, items: list[_WorkItem], outputs: list[torch.Tensor]) -> dict[str, _RequestState | None]:
        if self._batched_turn:
            return super()._synthesize(items, outputs)
        self._pending_async_finite_check = None
        pending: dict[str, _RequestState | None] = {}
        active_indices: list[int] = []
        active: list[_WorkItem] = []
        unstarted: list[tuple[int, _WorkItem]] = []
        for index, item in enumerate(items):
            if not item.has_payload:
                continue
            if not item.tokens.numel() and (item.previous is None or not item.previous.token2wav.started):
                unstarted.append((index, item))
                continue
            active_indices.append(index)
            active.append(item)

        def _commit_text_and_state(index: int, item: _WorkItem, audio: torch.Tensor, state: _TurnState) -> None:
            outputs[item.output_index] = audio
            previous = item.previous.token2wav if item.previous is not None else None
            text = item.segment_text_utf8
            if previous is not None and previous.pending_text is not None:
                text = torch.cat((previous.pending_text, text))
            if text.numel() and not item.last_chunk and not audio.numel():
                state = replace(state, pending_text=text)
                text = text[:0]
            if item.last_chunk and text.numel() and not audio.numel():
                items[index] = replace(item, segment_text_utf8=text, text_without_audio=True)
            elif text is not item.segment_text_utf8:
                items[index] = replace(item, segment_text_utf8=text)
            pending[item.state_id] = (
                None
                if item.last_chunk
                else _RequestState(item.cache_epoch, item.chunk_seq, item.prompt_cache_id, item.prompt_wav, state)
            )

        for index, item in unstarted:
            _commit_text_and_state(index, item, outputs[item.output_index], _TurnState({}, {}, started=False))

        if not active:
            return pending
        use_async_cuda = bool(getattr(self, "_emit_cuda_audio_async", False)) and type(self.backend) is CausalVocoder
        has_batch_decode = callable(getattr(type(self.backend), "decode_batch", None))
        decoded = (
            self.backend.decode_batch(active, async_cuda_audio=True)
            if use_async_cuda
            else (
                self.backend.decode_batch(active)
                if has_batch_decode
                else [self.backend.decode(item) for item in active]
            )
        )
        if use_async_cuda:
            self._pending_async_finite_check = getattr(self.backend, "_last_async_finite_check", None)
            self.backend._last_async_finite_check = None
        for index, item, (audio, state) in zip(active_indices, active, decoded, strict=True):
            _commit_text_and_state(index, item, audio, state)
        return pending

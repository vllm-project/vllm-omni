# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import functools
import heapq
import inspect
import itertools
import time
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda import CUDAGraph
from vllm.logger import init_logger
from vllm.platforms import current_platform

from vllm_omni.platforms.interface import pause_gc_during_capture
from vllm_omni.utils.device_copy import DeviceStager, PinnedHostBuffer, index_to_device, to_device_nonblocking

logger = init_logger(__name__)

# Log an aggregated eager-fallback census after this many fallbacks, so a
# deployment has a recurring signal besides each shape's one-time WARNING.
_EAGER_FALLBACK_SUMMARY_EVERY = 100


def _graph_api(device: torch.device):
    """Keep capture mechanics device-specific and graph layouts shared."""
    return torch.npu if device.type == "npu" else torch.cuda


def _new_graph(device: torch.device):
    return torch.npu.NPUGraph() if device.type == "npu" else CUDAGraph()


def _graph_execution_context(device: torch.device):
    if device.type != "npu":
        return nullcontext()
    from vllm_omni.platforms.npu.models.step_audio2_token2wav import npu_token2wav_sdpa_context

    return npu_token2wav_sdpa_context(require_math=True)


def _check_graph_failure(wrapper) -> None:
    if getattr(wrapper, "_failed", False):
        raise RuntimeError("Code2Wav NPUGraph capture failed; restart the stage before retrying")


def _raise_npu_capture_failure(wrapper) -> None:
    # A failed NPU capture can poison allocator/RNG state. Do not flush graph
    # pools or promise an eager fallback in this process.
    if wrapper.device.type == "npu":
        wrapper._failed = True
        raise RuntimeError("Code2Wav NPUGraph capture failed; restart the stage before retrying")


def codec_frame_range(value, *, name: str) -> range:
    """An inclusive ``[first, last]`` codec-frame range from the connector extra (empty: off)."""
    if value is None or (isinstance(value, (list, tuple)) and len(value) == 0):
        return range(0)
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not 1 <= int(value[0]) <= int(value[1]):
        raise ValueError(f"MiniCPM-o {name} must be [first, last] codec frames with 1 <= first <= last, got {value!r}")
    return range(int(value[0]), int(value[1]) + 1)


def empty_hift_outputs(speech_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFT ``(speech, source)`` for a zero-width mel, without launching the vocoder."""
    batch_size = int(speech_feat.shape[0])
    return speech_feat.new_empty((batch_size, 0)), speech_feat.new_empty((batch_size, 1, 0))


def _tensor_signature(value: torch.Tensor | None) -> tuple:
    if value is None:
        return (None,)
    return tuple(value.shape), str(value.dtype), str(value.device)


def _memory_snapshot(device: torch.device) -> tuple[int, int] | None:
    """(allocated, reserved) bytes, or None when the device cannot report them.

    Capture draws on the caching allocator, so these are the numbers that say
    what a capture cost. Free device memory is not: the allocator serves a
    capture out of memory it has already reserved, which is most of the device
    on a normally configured worker.
    """
    if device.type not in {"cuda", "npu"}:
        return None
    try:
        api = torch.npu if device.type == "npu" else torch.accelerator
        return int(api.memory_allocated(device)), int(api.memory_reserved(device))
    except Exception:
        return None


def _memory_peak(device: torch.device) -> tuple[int, int] | None:
    """Return allocator peak (allocated, reserved) bytes when available.

    A before/after delta misses transient capture workspaces.  Peak counters
    are the useful signal for deciding whether another graph bucket is safe;
    they are sampled without synchronizing and are therefore cheap enough for
    capture telemetry.
    """
    if device.type not in {"cuda", "npu"}:
        return None
    try:
        api = torch.npu if device.type == "npu" else torch.accelerator
        return (
            int(api.max_memory_allocated(device)),
            int(api.max_memory_reserved(device)),
        )
    except Exception:
        return None


def _format_memory_delta(before: tuple[int, int] | None, after: tuple[int, int] | None) -> str:
    if before is None or after is None:
        return ""
    mib = 1024 * 1024
    return (
        f" [allocated {after[0] / mib:.1f} MiB (+{(after[0] - before[0]) / mib:.1f}), "
        f"reserved {after[1] / mib:.1f} MiB (+{(after[1] - before[1]) / mib:.1f})]"
    )


def _align_up(n: int, bucket: int) -> int:
    if n <= 0 or bucket <= 1:
        return max(0, n)
    return ((n + bucket - 1) // bucket) * bucket


class HiFTGraphWrapper:
    def __init__(self, token2wav, connector_config, capture_batch_sizes, max_serial_batch: int | None = None):
        self.decode_fn = token2wav.hift.inference
        self.graph_fn = token2wav.hift._inference_pre_istft
        self.finalize_fn = token2wav.hift._finalize_decode
        # torch.istft reads the overlap envelope back on the caller stream
        # (aten::equal → item → cudaStreamSynchronize) after every chunk.
        enable_cached_istft = getattr(token2wav.hift, "enable_cached_istft", None)
        if callable(enable_cached_istft):
            enable_cached_istft()
        self.codec_chunk_frames = connector_config["codec_chunk_frames"]
        self.initial_codec_chunk_frames = int(connector_config.get("initial_codec_chunk_frames", 0))
        self.codec_left_context_frames = connector_config["codec_left_context_frames"]
        lookahead_layer = getattr(token2wav.flow.encoder, "pre_lookahead_layer", None)
        pre_lookahead_len = getattr(lookahead_layer, "pre_lookahead_len", None)
        self.pre_lookahead_len = int(pre_lookahead_len) if pre_lookahead_len is not None else 3
        self.mel_cache_len = int(token2wav.mel_cache_len)
        self.source_cache_len = int(token2wav.source_cache_len)
        self.mel_frames = int(token2wav.hift.conv_pre.in_channels)
        self.flow_upsample_rate = int(getattr(token2wav.flow, "token_mel_ratio", 2))
        self.extra_codec_chunk_frames = [int(c) for c in connector_config.get("hift_graph_codec_chunk_frames") or ()]
        # Mel-width grid for tail chunks (0 disables). The K-step flow hands
        # stage 2 eight-frame quanta, so tail chunks arrive at widths such as
        # 24/44 that no steady-state bucket covers; padding their mel width up
        # to this grid replays them on a nearby bucket instead of the eager
        # vocoder. See ``_width_pad_target``.
        self.width_pad_bucket = int(connector_config.get("hift_graph_width_bucket", 16))
        if self.width_pad_bucket < 0:
            raise ValueError("MiniCPM-o hift_graph_width_bucket must be >= 0")
        self.capture_bucket_size, self.capture_source_cache_len = self.derive_capture_bucket_size()
        # The only (mel_frames, cache_source_len) shapes ever lazily captured: a duplex first chunk's
        # arbitrary width is seen once, and capturing it would stall every stream for one replay.
        self._legit_shapes = set(zip(self.capture_bucket_size, self.capture_source_cache_len, strict=True))
        # Exact-shape graphs (default off): vocoder shapes outside the buckets (a short first chunk, a merged
        # backlog continuation) captured with the buckets at ``hift_graph_exact_batch_sizes`` and replayed
        # unpadded, so they run eager HiFT's kernels; other batch sizes of these shapes stay eager.
        self.first_chunk_frames, self.continuation_frames = (
            codec_frame_range(connector_config.get(name), name=name)
            for name in ("hift_graph_first_chunk_frames", "hift_graph_continuation_frames")
        )
        self.exact_batch_sizes = sorted(
            {int(b) for b in connector_config.get("hift_graph_exact_batch_sizes") or (1,) if int(b) > 0}
        )
        self.exact_shapes = self.derive_exact_shapes()
        # Ordered (capture order) and hashable (replay lookups).
        self._exact_keys = dict.fromkeys((b, *shape) for b in self.exact_batch_sizes for shape in self.exact_shapes)
        self.capture_batch_sizes = capture_batch_sizes
        self.graph: dict[tuple[int, int, int], torch.cuda.CUDAGraph] = {}
        self.static_speech_inputs: dict[tuple[int, int, int], torch.Tensor] = {}
        self.static_magnitude_outputs: dict[tuple[int, int, int], torch.Tensor] = {}
        self.static_phase_outputs: dict[tuple[int, int, int], torch.Tensor] = {}
        self.static_cache_source_inputs: dict[tuple[int, int, int], torch.Tensor] = {}
        self.static_cache_source_outputs: dict[tuple[int, int, int], torch.Tensor] = {}
        parameter = next(token2wav.hift.parameters())
        self.device = parameter.device
        self.dtype = parameter.dtype
        enable_parallel = getattr(token2wav.hift, "enable_parallel_cuda_resblocks", None)
        if self.device.type == "cuda" and torch.version.hip is None and callable(enable_parallel):
            enable_parallel(self.device)
        if self.device.type == "npu":
            token2wav.hift.enable_npu_graph_stft()
        self.max_lazy_graphs = int(connector_config.get("hift_max_lazy_graphs", 8))
        if self.max_lazy_graphs < 0:
            raise ValueError("MiniCPM-o hift_max_lazy_graphs must be >= 0")
        self.lazy_graph_count = 0
        # Request-shaped eager fallbacks, ``(batch, mel_frames, cache_source_len)``
        # -> count. The exact-shape capture config is empirical (a merged
        # backlog continuation has no derivable width cap), so these counts
        # are what says a width has outgrown the config instead of the miss
        # silently repeating on every decode call. The key is the request's
        # width -- the width a padded replay was served at is not part of it.
        self._eager_fallbacks: dict[tuple[int, int, int], int] = {}
        self._eager_fallback_total = 0
        self.max_serial_batch = 4 if max_serial_batch is None else int(max_serial_batch)

    def _count_eager_fallback(self, key: tuple[int, int, int], reason: str) -> None:
        self._eager_fallbacks[key] = self._eager_fallbacks.get(key, 0) + 1
        self._eager_fallback_total += 1
        if self._eager_fallbacks[key] == 1:
            logger.warning("Eager HiFT fallback (%s) for shape %s", reason, key)
        if self._eager_fallback_total % _EAGER_FALLBACK_SUMMARY_EVERY == 0:
            logger.info("Eager HiFT fallback census (%d total): %s", self._eager_fallback_total, self._eager_fallbacks)

    def _chunk_mel_frames(self, codec_frames: int) -> int:
        return (int(codec_frames) + self.codec_left_context_frames - self.pre_lookahead_len) * self.flow_upsample_rate

    def derive_capture_bucket_size(self):
        chunk_mel_frames = self._chunk_mel_frames(self.codec_chunk_frames)
        shapes = [(chunk_mel_frames, 0), (chunk_mel_frames + self.mel_cache_len, self.source_cache_len)]
        if self.initial_codec_chunk_frames and self.initial_codec_chunk_frames != self.codec_chunk_frames:
            first_frames = self._chunk_mel_frames(self.initial_codec_chunk_frames)
            if first_frames <= self.mel_cache_len:
                raise ValueError("MiniCPM-o initial codec chunk must emit audio beyond the HiFT mel cache")
            shapes.append((first_frames, 0))
        for codec_frames in self.extra_codec_chunk_frames:
            mel_frames = self._chunk_mel_frames(codec_frames)
            if mel_frames <= self.mel_cache_len:
                raise ValueError("MiniCPM-o hift_graph_codec_chunk_frames must emit audio beyond the HiFT mel cache")
            shapes += [(mel_frames, 0), (mel_frames + self.mel_cache_len, self.source_cache_len)]
        widest = max(shape[0] for shape in shapes)
        if self.width_pad_bucket > 1:
            # Width-aligned buckets so a tail chunk pads up to the next grid
            # point instead of the single widest steady bucket (up to 2.4x less
            # vocoder work per replay). Both the first-chunk (cache 0) and the
            # continuation (cache 3840) forms are needed: tails arrive in both.
            for mel_frames in range(self.width_pad_bucket, widest, self.width_pad_bucket):
                if mel_frames <= self.mel_cache_len:
                    continue
                shapes += [(mel_frames, 0), (mel_frames + self.mel_cache_len, self.source_cache_len)]
        shapes = list(dict.fromkeys(shapes))
        return [shape[0] for shape in shapes], [shape[1] for shape in shapes]

    def derive_exact_shapes(self) -> list[tuple[int, int]]:
        """``(mel_frames, cache_source_len)`` of the exact-shape graphs, outside the buckets."""
        shapes = [(self._chunk_mel_frames(f), 0) for f in self.first_chunk_frames] + [
            (self._chunk_mel_frames(f) + self.mel_cache_len, self.source_cache_len) for f in self.continuation_frames
        ]
        return list(dict.fromkeys(s for s in shapes if s[0] > 0 and s not in self._legit_shapes))

    def capture(self):
        for batch_size in self.capture_batch_sizes:
            for mel_frames, source_cache_len in zip(
                self.capture_bucket_size,
                self.capture_source_cache_len,
                strict=True,
            ):
                self._capture(batch_size, mel_frames, source_cache_len)
        self.capture_exact()

    def capture_exact(self) -> int:
        """Capture the exact-shape graphs (``derive_exact_shapes``); returns how many are new."""
        before, started, memory_before = len(self.graph), time.perf_counter(), _memory_snapshot(self.device)
        for key in self._exact_keys:
            self._capture(*key)
        if self._exact_keys:
            logger.info(
                "Captured %d exact-shape HiFT device graphs in %.1f s%s",
                len(self.graph) - before,
                time.perf_counter() - started,
                _format_memory_delta(memory_before, _memory_snapshot(self.device)),
            )
        return len(self.graph) - before

    def _capture(
        self,
        batch_size: int,
        mel_frames: int,
        source_cache_len: int,
    ):
        _check_graph_failure(self)
        if _graph_api(self.device).is_current_stream_capturing():
            raise RuntimeError("Cannot capture HiFT graph during an active stream capture")

        key = (batch_size, mel_frames, source_cache_len)

        if key in self.graph:
            return

        static_mel = torch.zeros(batch_size, self.mel_frames, mel_frames, device=self.device, dtype=self.dtype)
        static_source_cache = torch.zeros(batch_size, 1, source_cache_len, device=self.device, dtype=self.dtype)
        try:
            current_stream = _graph_api(self.device).current_stream(self.device)
            warmup_stream = _graph_api(self.device).Stream(device=self.device)
            warmup_stream.wait_stream(current_stream)
            with _graph_api(self.device).stream(warmup_stream), torch.no_grad(), _graph_execution_context(self.device):
                for _ in range(3):
                    warmup_outputs = self.graph_fn(static_mel, static_source_cache)
            current_stream.wait_stream(warmup_stream)
            del warmup_outputs

            graph = _new_graph(self.device)
            with (
                torch.no_grad(),
                _graph_execution_context(self.device),
                pause_gc_during_capture(),
                _graph_api(self.device).graph(graph, pool=current_platform.get_global_graph_pool()),
            ):
                static_magnitude_output, static_phase_output, static_cache_source_output = self.graph_fn(
                    static_mel,
                    static_source_cache,
                )
        except Exception:
            _raise_npu_capture_failure(self)
            raise

        self.graph[key] = graph
        self.static_speech_inputs[key] = static_mel
        self.static_cache_source_inputs[key] = static_source_cache

        self.static_magnitude_outputs[key] = static_magnitude_output
        self.static_phase_outputs[key] = static_phase_output
        self.static_cache_source_outputs[key] = static_cache_source_output
        # The cached ISTFT still synchronizes the first time it sees a frame
        # count: once for the envelope check, and once inside cuFFT while it
        # builds the plan for that length. Do both here, off the request path,
        # so replay of this shape does not drain kernels already queued on
        # the caller stream.
        # Capture records kernels without executing them; populate the outputs
        # before running the eager ISTFT. Replay slices to the actual batch,
        # and cuFFT plans include the batch dimension, so prime every slice.
        graph.replay()
        for rows in range(1, batch_size + 1):
            self.finalize_fn(static_magnitude_output[:rows], static_phase_output[:rows])
        logger.info("Captured HiFT device graph for shape %s", key)

    def replay(self, speech_feat, cache_source):
        _check_graph_failure(self)
        if int(speech_feat.shape[2]) == 0:
            return empty_hift_outputs(speech_feat)
        if _graph_api(self.device).is_current_stream_capturing():
            logger.info("Falling back to eager HiFT inference during an active stream capture")
            return self.decode_fn(speech_feat, cache_source)

        batch_size = speech_feat.shape[0]
        num_frames = speech_feat.shape[2]
        cache_source_len = cache_source.shape[2]

        # An already-captured exact continuation key replays directly: the
        # padding branch below only consults _legit_shapes, so an exact key
        # off the bucket grid -- a captured continuation/tail shape such as
        # (1, 28, 3840) -- would be padded away from its own graph and pay
        # for a wider bucket's replay or fall back to eager.
        exact_key = (batch_size, num_frames, cache_source_len)
        if exact_key in getattr(self, "_exact_keys", ()) and exact_key in self.graph:
            return self._replay_key(exact_key, speech_feat, cache_source)

        # Tail chunks off the bucket grid pad up to the next width bucket and
        # crop the waveform back afterwards; replays stay on captured graphs.
        padded_frames = None
        if (num_frames, cache_source_len) not in self._legit_shapes:
            pad_target = self._width_pad_target(num_frames, cache_source_len)
            if pad_target is not None:
                padded_frames = num_frames
                pad = pad_target - num_frames
                speech_feat = torch.cat(
                    [speech_feat, speech_feat[:, :, -1:].expand(-1, -1, pad)],
                    dim=2,
                ).contiguous()
                num_frames = pad_target
        if padded_frames is not None:
            speech, next_cache_source = self._replay_frames(
                speech_feat, cache_source, num_frames, cache_source_len, batch_size, census_width=padded_frames
            )
            hop = int(speech.shape[-1]) // int(num_frames)
            # The generator emits hop source samples per mel frame and grafts
            # the caller's cache onto the head, so the pad frames' samples sit
            # on the tail of next_cache_source. Crop them off before the caller
            # re-slices its fixed cache window, or the replicated tail frames'
            # samples enter the next chunk's conditioning.
            pad = num_frames - padded_frames
            if pad and next_cache_source.shape[-1] >= pad * hop:
                next_cache_source = next_cache_source[..., : next_cache_source.shape[-1] - pad * hop]
            return speech[..., : padded_frames * hop].contiguous(), next_cache_source

        return self._replay_frames(speech_feat, cache_source, num_frames, cache_source_len, batch_size)

    def _width_pad_target(self, num_frames: int, cache_source_len: int) -> int | None:
        """Narrowest capture bucket at or above ``num_frames`` for this cache length.

        ``hift_graph_width_bucket: 0`` disables width padding: tail chunks
        then run eager instead of on a padded replay of a chunk-width graph.
        """
        if self.width_pad_bucket == 0:
            return None
        candidates = [
            frames for frames, cache_len in self._legit_shapes if cache_len == cache_source_len and frames >= num_frames
        ]
        return min(candidates) if candidates else None

    def _replay_frames(self, speech_feat, cache_source, num_frames, cache_source_len, batch_size, census_width=None):
        # ``num_frames`` is the width the replay runs at (already padded on the
        # width-padding path); fallback counts are keyed by the request's own
        # width instead, so the census stays one merged view per request width.
        census_width = num_frames if census_width is None else census_width
        census_key = (batch_size, census_width, cache_source_len)
        exact_key = (batch_size, num_frames, cache_source_len)
        if exact_key in getattr(self, "_exact_keys", ()) and exact_key in self.graph:
            # An exact-shape graph: same shape as the eager call, no padding.
            return self._replay_key(exact_key, speech_feat, cache_source)

        if (num_frames, cache_source_len) not in self._legit_shapes:
            # Never lazily captured (see ``_legit_shapes``): one eager call over the whole batch.
            logger.info("Eager HiFT for shape %s outside the capture buckets", exact_key)
            self._count_eager_fallback(census_key, "shape outside the capture buckets")
            return self.decode_fn(speech_feat, cache_source)

        target_b = next((b for b in sorted(self.capture_batch_sizes) if b >= batch_size), None)

        if target_b is None:
            buckets = sorted(self.capture_batch_sizes)
            if self.device.type == "cuda" and buckets and batch_size <= 2 * buckets[-1]:
                split = buckets[-1]
                remainder = next(b for b in buckets if b >= batch_size - split)
                first = (split, num_frames, cache_source_len)
                second = (remainder, num_frames, cache_source_len)
                if first in self.graph and second in self.graph:
                    audio1, src1 = self._replay_key(first, speech_feat[:split], cache_source[:split])
                    audio2, src2 = self._replay_key(second, speech_feat[split:], cache_source[split:])
                    return torch.cat((audio1, audio2)), torch.cat((src1, src2))
            if 1 in self.capture_batch_sizes and 1 < batch_size <= self.max_serial_batch:
                speeches = []
                sources = []
                for b in range(batch_size):
                    sp, src = self.replay(speech_feat[b : b + 1], cache_source[b : b + 1])
                    speeches.append(sp)
                    sources.append(src)
                return torch.cat(speeches, dim=0), torch.cat(sources, dim=0)
            logger.info("Falling back to eager HiFT inference for unsupported batch size %d", batch_size)
            self._count_eager_fallback(census_key, f"unsupported batch size {batch_size}")
            return self.decode_fn(speech_feat, cache_source)

        key = (target_b, num_frames, cache_source_len)

        if key not in self.graph:
            if self.lazy_graph_count >= self.max_lazy_graphs:
                logger.info("Falling back to eager HiFT inference after reaching the lazy Graph limit")
                self._count_eager_fallback(census_key, "lazy capture limit reached")
                return self.decode_fn(speech_feat, cache_source)
            logger.info("Lazily capturing HiFT device graph for shape %s", key)
            self._capture(*key)
            self.lazy_graph_count += 1

        return self._replay_key(key, speech_feat, cache_source)

    def replay_from_parts(self, old_mel, chunk_mel, cache_source):
        """Replay an existing exact-batch graph without materializing concatenated mel.

        Return ``None`` when the regular replay policy must handle the inputs.
        No capture, padding, or partial input writes happen on a miss.
        """
        _check_graph_failure(self)
        batch_size = int(chunk_mel.shape[0])
        old_frames = int(old_mel.shape[2])
        key = (batch_size, old_frames + int(chunk_mel.shape[2]), int(cache_source.shape[2]))
        if key not in self.graph or key[1] == 0:
            return None
        if key not in getattr(self, "_exact_keys", ()) and (
            key[1:] not in self._legit_shapes or batch_size not in self.capture_batch_sizes
        ):
            return None
        if _graph_api(self.device).is_current_stream_capturing():
            return None
        static_mel = self.static_speech_inputs[key]
        static_source = self.static_cache_source_inputs[key]
        if (
            old_mel.shape[:2] != chunk_mel.shape[:2]
            or chunk_mel.shape[:2] != static_mel.shape[:2]
            or cache_source.shape != static_source.shape
            or any(t.device != static_mel.device or t.dtype != static_mel.dtype for t in (old_mel, chunk_mel))
            or cache_source.device != static_source.device
            or cache_source.dtype != static_source.dtype
        ):
            return None
        if old_frames:
            static_mel[..., :old_frames].copy_(old_mel)
        if chunk_mel.shape[2]:
            static_mel[..., old_frames:].copy_(chunk_mel)
        if cache_source.shape[2]:
            static_source.copy_(cache_source)
        return self._replay_outputs(key, batch_size)

    def _replay_key(self, key, speech_feat, cache_source):
        """Replay the captured graph ``key`` on a batch of at most ``key[0]`` rows."""
        batch_size = speech_feat.shape[0]
        static_speech_inputs = self.static_speech_inputs[key]
        static_cache_sources = self.static_cache_source_inputs[key]
        # Every live row is overwritten below; only padded rows need clearing
        # when replaying a larger capture bucket after a fuller batch.
        if batch_size < key[0]:
            static_speech_inputs[batch_size:].zero_()
            static_cache_sources[batch_size:].zero_()
        static_speech_inputs[:batch_size].copy_(speech_feat)
        static_cache_sources[:batch_size].copy_(cache_source)
        return self._replay_outputs(key, batch_size)

    def _replay_outputs(self, key, batch_size):
        self.graph[key].replay()
        static_magnitude_output = self.static_magnitude_outputs[key]
        static_phase_output = self.static_phase_outputs[key]
        static_cache_source_output = self.static_cache_source_outputs[key]
        cache_source = static_cache_source_output[:batch_size].clone()
        # The eager ISTFT/clamp finalizer returns owned storage. The source
        # cache above is a captured output and still needs its own copy.
        speech = self.finalize_fn(static_magnitude_output[:batch_size], static_phase_output[:batch_size])
        return speech, cache_source


_EULER_PACK_KERNEL = None


def _get_fused_euler_update_pack_kernel():
    global _EULER_PACK_KERNEL
    if _EULER_PACK_KERNEL is not None:
        return None if _EULER_PACK_KERNEL is False else _EULER_PACK_KERNEL
    if torch.version.hip is not None:
        _EULER_PACK_KERNEL = False
        return None
    try:
        from vllm.triton_utils import tl, triton
    except Exception:
        _EULER_PACK_KERNEL = False
        return None

    @triton.jit(do_not_specialize=("batch_size", "c_x", "width", "total_c"))
    def _fused_euler_update_pack_kernel(
        cur_x_ptr,
        est_ptr,
        est_in_ptr,
        batch_size,
        c_x,
        width,
        total_c,
        dt,
        c_cond,
        c_uncond,
        write_pack: tl.constexpr,
        block_c: tl.constexpr,
        est_is_transposed: tl.constexpr = False,
    ):
        idx = tl.program_id(0)
        b = idx // width
        t = idx % width
        c_offs = tl.arange(0, block_c)
        cm = c_offs < c_x
        b_i64 = b.to(tl.int64)
        bs_i64 = batch_size.to(tl.int64)
        cx_i64 = c_x.to(tl.int64)
        w_i64 = width.to(tl.int64)
        tc_i64 = total_c.to(tl.int64)
        c_i64 = c_offs.to(tl.int64)
        t_i64 = t.to(tl.int64)
        off_c = (b_i64 * cx_i64 + c_i64) * w_i64 + t_i64
        if est_is_transposed:
            off_ec = (b_i64 * w_i64 + t_i64) * cx_i64 + c_i64
            off_eu = ((b_i64 + bs_i64) * w_i64 + t_i64) * cx_i64 + c_i64
        else:
            off_ec = off_c
            off_eu = ((b_i64 + bs_i64) * cx_i64 + c_i64) * w_i64 + t_i64
        cx = tl.load(cur_x_ptr + off_c, mask=cm, other=0.0)
        ec = tl.load(est_ptr + off_ec, mask=cm, other=0.0)
        eu = tl.load(est_ptr + off_eu, mask=cm, other=0.0)
        nx = cx + dt * (c_cond * ec - c_uncond * eu)
        tl.store(cur_x_ptr + off_c, nx, mask=cm)
        if write_pack:
            dst_c = (b_i64 * w_i64 + t_i64) * tc_i64 + c_i64
            dst_u = ((b_i64 + bs_i64) * w_i64 + t_i64) * tc_i64 + c_i64
            tl.store(est_in_ptr + dst_c, nx, mask=cm)
            tl.store(est_in_ptr + dst_u, nx, mask=cm)

    _EULER_PACK_KERNEL = _fused_euler_update_pack_kernel
    return _EULER_PACK_KERNEL


def _euler_step(
    cur_x: torch.Tensor,
    estimate: torch.Tensor,
    dt: float,
    inference_cfg_rate: float,
    batch_size: int,
) -> torch.Tensor:
    """One Euler step of the CFG-guided flow: ``cur_x + dt * ((1 + cfg) * cond - cfg * uncond)``."""
    conditional, unconditional = estimate.split(batch_size, dim=0)
    velocity = (1.0 + inference_cfg_rate) * conditional - inference_cfg_rate * unconditional
    return cur_x + dt * velocity


def _euler_timeline(n_timesteps: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, list[float]]:
    """The cosine Euler timeline and its step sizes, read to the host once."""
    t = torch.linspace(0, 1, n_timesteps + 1, device=device, dtype=dtype)
    timeline = 1 - torch.cos(t * 0.5 * torch.pi)
    return timeline, (timeline[1:] - timeline[:-1]).tolist()


_DTYPE_MAP = {str(dtype): dtype for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.bool)}


# Frame granularity of the shared attention cache storage.
_ATT_FRAME_ALIGN = 16
_minus_ones = functools.partial(torch.full, fill_value=-1)


def _capture_query_width(mel_width: int, bucket: int | tuple[int, ...], tail_width: int = 0) -> int:
    """Snap the query axis onto the Whole-Euler capture grid.

    ``_cfm_pad_frames`` already aligns onto ``bucket_frames=16``, which is why
    12+4 and 10+6 share a graph (``test_whole_euler_same_bucket_different_padding_hits_cache``)
    but 16/32/48/64 stay distinct (``test_varied_chunk_lengths_collapse_onto_few_widths``).
    The capture bucket reuses that same pad-and-mask scheme so those
    decode widths collapse onto one CUDA graph; first-chunk widths above the
    bucket (e.g. 304) align up separately so streaming replay stays on the
    small decode graph.

    Ascending widths (``query_widths``) snap to the narrowest one holding the chunk (a duplex
    unit and a turn chunk keep their own width), past the widest aligns up on it.
    """
    if isinstance(bucket, tuple):
        bucket = next((width for width in bucket if mel_width <= width), bucket[-1]) if bucket else 0
    if bucket <= 1:
        return int(mel_width)
    if mel_width <= bucket:
        return int(bucket)
    if mel_width <= tail_width:
        return tail_width
    return _align_up(int(mel_width), int(bucket))


def _capture_offset(offset: int, bucket: int, steady: int) -> int:
    """Snap an estimator-cache length onto the Whole-Euler offset grid (one graph per first-chunk size otherwise).

    Anchored at the steady ``prompt + 100`` length so the steady solve is never
    padded; shorter caches round up in ``bucket``-frame steps, the padded frames
    masked out of attention (``_build_capture_mask``), so no row's result changes.
    """
    offset = int(offset)
    if bucket <= 1 or offset <= 0:
        return offset
    if 0 < steady and offset <= steady:
        return steady - ((steady - offset) // bucket) * bucket
    return _align_up(offset, bucket)


def _pad_query_for_capture(
    x: torch.Tensor,
    mu_cfg: torch.Tensor,
    cond_cfg: torch.Tensor | None,
    query_cap: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pad query tensors to ``query_cap`` the same way ``_decode_cfm`` pads to 16.

    ``mu``/``cond`` replicate the last frame (closer continuation than silence);
    ``x`` is zeroed on the pad so the Euler state does not integrate noise there.
    """
    extra = int(query_cap) - int(mu_cfg.shape[2])
    if extra <= 0:
        return x, mu_cfg, cond_cfg
    return (
        F.pad(x, (0, extra)),
        F.pad(mu_cfg, (0, extra), mode="replicate"),
        None if cond_cfg is None else F.pad(cond_cfg, (0, extra), mode="replicate"),
    )


def _build_capture_mask(
    *,
    attn_mask: torch.Tensor | None,
    batch_size: int,
    query_cap: int,
    offset: int,
    mel_width: int,
    mel_frames: int,
    device: torch.device,
    offset_cap: int | None = None,
    key_masks: dict[tuple, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Always-on attention mask in the capture layout, so presence-of-mask is not a graph key.

    The DiT puts the current chunk ahead of its cache (stepaudio2
    ``Attention.forward_chunk``: ``torch.cat([k, k_cache], dim=2)``). The
    caller's keys are therefore ``[current(mel_width) | cache(offset)]`` while
    the captured graph sees ``[current(query_cap) | cache(offset)]``: the cache
    block moves to ``query_cap`` and the capture padding in between is never
    attended. A missing caller mask means "attend to the valid prefix".

    Capture-padding query rows reuse the first row's keys. Their output is
    dropped, but an all-False row makes SDPA emit NaN there, and a NaN value in
    a masked key still poisons real rows through ``0 * NaN`` in ``P @ V``.
    """
    query_cap = int(query_cap)
    offset = int(offset)
    mel_width = int(mel_width)
    # ``offset_cap`` columns of cache follow the query block; the ones past the
    # request's own ``offset`` are ``_capture_offset`` padding and stay False.
    offset_cap = offset if offset_cap is None else int(offset_cap)
    if attn_mask is None:
        # Uniform rows and capture-padding queries all attend to the same
        # keys. Cache only that vector; expand is a view and graph input
        # copies materialize it in the arena. Ragged caller masks stay dynamic.
        key = (query_cap, offset_cap, offset, mel_width, mel_frames, device)
        mask = None if key_masks is None else key_masks.get(key)
        if mask is None:
            mask = torch.zeros(1, 1, query_cap + offset_cap, dtype=torch.bool, device=device)
            if mel_width > 0:
                mask[..., : int(mel_frames)] = True
                if offset > 0:
                    mask[..., query_cap : query_cap + offset] = True
            if key_masks is not None:
                if len(key_masks) >= 64:
                    key_masks.pop(next(iter(key_masks)))
                key_masks[key] = mask
        return mask.expand(2 * int(batch_size), query_cap, -1)
    mask = torch.zeros(
        2 * int(batch_size),
        query_cap,
        query_cap + offset_cap,
        dtype=torch.bool,
        device=device,
    )
    mask[:, :mel_width, :mel_width] = attn_mask[:, :mel_width, :mel_width]
    if offset > 0:
        mask[:, :mel_width, query_cap : query_cap + offset] = attn_mask[:, :mel_width, mel_width : mel_width + offset]
    if query_cap > mel_width:
        mask[:, mel_width:] = mask[:, :1]
    return mask


def _pad_invalid_queries(mask: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Queries past each CFG row's ``lengths`` take its first query's keys: dropped, but never empty."""
    invalid = torch.arange(int(mask.shape[1]), device=mask.device).unsqueeze(0) >= lengths.unsqueeze(1)
    return torch.where(invalid.unsqueeze(2), mask[:, :1], mask)


_SLOT_MASK_KERNELS = None


def _get_slot_mask_kernels():
    global _SLOT_MASK_KERNELS
    if _SLOT_MASK_KERNELS is not None:
        return None if _SLOT_MASK_KERNELS is False else _SLOT_MASK_KERNELS
    if torch.version.hip is not None:
        _SLOT_MASK_KERNELS = False
        return None
    try:
        from vllm.triton_utils import tl, triton
    except Exception:
        _SLOT_MASK_KERNELS = False
        return None

    @triton.jit(
        do_not_specialize=("keys", "mel_width", "query_cap", "pool_frames", "sc_r", "sc_k", "sm_r", "sm_q", "sm_k")
    )
    def _build_slot_mask_ragged_kernel(
        columns_ptr,
        attn_mask_ptr,
        lengths_ptr,
        out_ptr,
        keys,
        mel_width,
        query_cap,
        pool_frames,
        sc_r,
        sc_k,
        sm_r,
        sm_q,
        sm_k,
        block_k: tl.constexpr,
    ):
        r = tl.program_id(0)
        q = tl.program_id(1)
        row_len = tl.load(lengths_ptr + r)
        q_src = tl.where(q < row_len, q, 0)
        in_mel = q_src < mel_width
        k_offs = tl.arange(0, block_k)
        r_i64 = r.to(tl.int64)
        col_row = columns_ptr + r_i64 * sc_r
        mask_row = attn_mask_ptr + r_i64 * sm_r + q_src.to(tl.int64) * sm_q
        out_row = out_ptr + (r_i64 * query_cap + q.to(tl.int64)) * pool_frames
        for k0 in range(0, keys, block_k):
            k = k0 + k_offs
            km = in_mel & (k < keys)
            m = tl.load(mask_row + k.to(tl.int64) * sm_k, mask=km, other=0)
            col = tl.load(col_row + k.to(tl.int64) * sc_k, mask=km, other=pool_frames)
            valid = km & (m != 0) & (col >= 0) & (col < pool_frames)
            tl.store(out_row + col, True, mask=valid)

    @triton.jit(do_not_specialize=("keys", "pool_frames", "sc_r", "sc_k"))
    def _build_slot_mask_uniform_kernel(
        columns_ptr,
        out_ptr,
        keys,
        pool_frames,
        sc_r,
        sc_k,
        block_k: tl.constexpr,
    ):
        r = tl.program_id(0)
        r_i64 = r.to(tl.int64)
        k_offs = tl.arange(0, block_k)
        col_row = columns_ptr + r_i64 * sc_r
        out_row = out_ptr + r_i64 * pool_frames
        for k0 in range(0, keys, block_k):
            k = k0 + k_offs
            km = k < keys
            col = tl.load(col_row + k.to(tl.int64) * sc_k, mask=km, other=pool_frames)
            valid = km & (col >= 0) & (col < pool_frames)
            tl.store(out_row + col, True, mask=valid)

    _SLOT_MASK_KERNELS = (_build_slot_mask_ragged_kernel, _build_slot_mask_uniform_kernel)
    return _SLOT_MASK_KERNELS


def _build_slot_mask_fused(
    columns: torch.Tensor,
    attn_mask: torch.Tensor | None,
    cfg_lengths: torch.Tensor | None,
    *,
    rows_cfg: int,
    mel_width: int,
    query_cap: int,
    keys: int,
    pool_frames: int,
) -> torch.Tensor | None:
    """Fused 1-launch CUDA/Triton slot-mask scatter + invalid-query pad (bit-exact)."""
    if (
        not columns.is_cuda
        or torch.version.hip is not None
        or columns.ndim != 2
        or columns.shape != (rows_cfg, keys)
        or pool_frames <= 0
        or query_cap <= 0
    ):
        return None
    kernels = _get_slot_mask_kernels()
    if kernels is None:
        return None
    ragged_k, uniform_k = kernels
    device = columns.device
    if attn_mask is None:
        key_mask = torch.zeros((rows_cfg, 1, pool_frames), dtype=torch.bool, device=device)
        if keys > 0:
            with torch.accelerator.device_index(device.index):
                uniform_k[(rows_cfg,)](
                    columns,
                    key_mask,
                    keys,
                    pool_frames,
                    int(columns.stride(0)),
                    int(columns.stride(1)),
                    block_k=128,
                    num_warps=4,
                )
        return key_mask.expand(rows_cfg, query_cap, pool_frames)
    if (
        cfg_lengths is None
        or not attn_mask.is_cuda
        or attn_mask.device != device
        or attn_mask.dtype != torch.bool
        or attn_mask.ndim != 3
        or int(attn_mask.shape[0]) not in (1, rows_cfg)
        or int(attn_mask.shape[1]) < mel_width
        or int(attn_mask.shape[2]) < keys
        or not cfg_lengths.is_cuda
        or cfg_lengths.device != device
        or cfg_lengths.ndim != 1
        or int(cfg_lengths.shape[0]) != rows_cfg
        or not cfg_lengths.is_contiguous()
    ):
        return None
    slot_mask = torch.zeros((rows_cfg, query_cap, pool_frames), dtype=torch.bool, device=device)
    if keys > 0 and mel_width > 0:
        sm_r = int(attn_mask.stride(0)) if int(attn_mask.shape[0]) > 1 else 0
        sm_q = int(attn_mask.stride(1)) if int(attn_mask.shape[1]) > 1 else 0
        sm_k = int(attn_mask.stride(2))
        with torch.accelerator.device_index(device.index):
            ragged_k[(rows_cfg, query_cap)](
                columns,
                attn_mask,
                cfg_lengths,
                slot_mask,
                keys,
                mel_width,
                query_cap,
                pool_frames,
                int(columns.stride(0)),
                int(columns.stride(1)),
                sm_r,
                sm_q,
                sm_k,
                block_k=128,
                num_warps=4,
            )
    return slot_mask


def _att_keep_ranges(total: int, keep: tuple[int, int] | None) -> list[tuple[int, int]]:
    """``(start, length)`` frame ranges of a new estimator cache that survive the streaming trim.

    Mirrors stepaudio2 ``Token2wav.stream``: once the cache outgrows
    ``prompt_len + 100`` frames it keeps the first ``prompt_len`` and the last
    100. ``keep`` is ``(prompt_len, 100)``; ``None`` keeps everything.
    """
    total = int(total)
    if keep is not None:
        prefix, suffix = int(keep[0]), int(keep[1])
        if total > prefix + suffix:
            return [(0, prefix), (total - suffix, suffix)]
    return [(0, total)]


def _whole_euler_att_segments(
    *,
    mel_width: int,
    query_cap: int,
    offset: int,
    keep: tuple[int, int] | None,
) -> list[tuple[int, int]]:
    """Frame segments of a Whole-Euler cache output, in caller layout and trimmed.

    The graph writes ``[current(query_cap) | cache(offset)]`` (current chunk
    first, see ``_build_capture_mask``); callers expect
    ``[current(mel_width) | cache(offset)]``. The segments skip the capture
    padding in between, then apply ``keep`` (``_att_keep_ranges``).
    """
    segments: list[tuple[int, int]] = []
    for start, length in _att_keep_ranges(mel_width + offset, keep):
        end = start + length
        if start < mel_width:
            segments.append((start, min(end, mel_width) - start))
        if end > mel_width:
            low = max(start, mel_width)
            segments.append((query_cap + low - mel_width, end - low))
    merged: list[tuple[int, int]] = []
    for start, length in segments:
        if merged and sum(merged[-1]) == start:
            merged[-1] = (merged[-1][0], merged[-1][1] + length)
        elif length > 0:
            merged.append((start, length))
    return merged


def _resized_frame_view(cache: torch.Tensor, frames: int) -> torch.Tensor | None:
    """``cache`` (..., L, width) as ``frames`` frames of its own allocation, or ``None`` when it has no room.

    Only a view of the first frames of a whole contiguous allocation
    qualifies, as ``WholeEulerCFMGraphWrapper.replay`` hands out: a cache
    allocated for its steady length then grows into it without a second copy.
    """
    width = int(cache.shape[-1])
    room = cache.stride(-3) // max(width, 1)
    full = (*cache.shape[:-2], room, width)
    strides, step = [], 1
    for size in reversed(full):
        strides.append(step)
        step *= size
    if (
        room < frames
        or cache.stride() != tuple(reversed(strides))
        or cache.storage_offset() != 0
        or cache.untyped_storage().nbytes() != step * cache.element_size()
    ):
        return None
    return cache.as_strided((*cache.shape[:-2], frames, width), cache.stride())


def _copy_attention_cache(target: torch.Tensor, source: torch.Tensor, *, max_copy_bytes: int = 0) -> None:
    """Copy an attention view in solver-step chunks when a copy limit is configured."""
    if (
        target.is_cuda
        and torch.version.hip is None
        and source.device == target.device
        and target.ndim == source.ndim == 7
        and target.shape == source.shape
        and target.dtype == source.dtype
        and target.stride()[-2:] == source.stride()[-2:] == (source.shape[-1], 1)
        and source.shape[-2] >= 96
        and source.numel() >= 2**19
        and not (source.is_contiguous() and target.is_contiguous())
    ):
        from ..ops.fused_cnn_cache import copy_kv_planes

        copy_kv_planes(target, source)
        return
    if not max_copy_bytes or source.numel() * source.element_size() <= max_copy_bytes or source.shape[0] <= 1:
        target.copy_(source)
        return
    bytes_per_step = source[0].numel() * source.element_size()
    step_count = max(1, max_copy_bytes // max(1, bytes_per_step))
    for step in range(0, int(source.shape[0]), step_count):
        target[step : step + step_count].copy_(source[step : step + step_count])


def _copy_frame_segments(
    dst: torch.Tensor,
    src: torch.Tensor,
    segments: list[tuple[int, int]],
    *,
    max_copy_bytes: int = 0,
    old_history_start: int | None = None,
) -> None:
    """Write attention history in frame order."""
    position = 0
    for start, length in segments:
        target = dst[..., position : position + length, :]
        source = src[..., start : start + length, :]
        if old_history_start is None or start - old_history_start != position:
            _copy_attention_cache(target, source, max_copy_bytes=max_copy_bytes)
        position += length


def _tensors_from_key(key: tuple) -> tuple[torch.Tensor, ...]:
    """Rebuild zero tensors from a cache key (shape, dtype, device tuples).

    Raises ``KeyError`` for a dtype the key cannot round-trip, so the caller
    can fall back to eager instead of capturing wrong-dtype static buffers.
    """
    tensors = []
    for shape, dtype_str, device_str in key[1:]:
        dtype = _DTYPE_MAP[dtype_str]
        device = torch.device(device_str)
        tensors.append(torch.zeros(shape, dtype=dtype, device=device))
    return tuple(tensors)


class CFMGraphWrapper:
    """Per-shape CUDA graph capture/replay for the CFM DiT estimator.

    Captures one blocks_forward_chunk call (in_proj -> DiT blocks -> final_layer)
    as the graph target. The 10-step Euler loop stays in Python, replaying
    the graph 10 times per decode.

    Graphs are retired a whole generation at a time rather than one at a time.
    Every capture shares one private memory pool, so a retired graph's blocks
    return to that pool while its live peers still hold those addresses in
    their recorded kernel arguments, and the next replay reads memory that now
    belongs to something else. Retiring the whole generation bounds the cache
    without ever leaving a live graph behind a freed one.

    Cache misses capture. A capture failure disables the wrapper for the rest
    of the process, while a key whose static buffers cannot be rebuilt sends
    only that one shape eager. Outputs are cloned after replay to prevent
    streaming cache corruption.
    """

    def __init__(
        self,
        graph_fn,
        *,
        max_graphs: int = 32,
    ) -> None:
        self.graph_fn = graph_fn
        self.max_graphs = int(max_graphs)
        self.device = next(graph_fn.__self__.parameters()).device
        # A non-positive budget means "no graphs", the same as
        # `enable_cfm_graph: false`. Clamping to 1 would instead build a
        # one-entry cache that flushes on every new shape.
        self.enabled = self.max_graphs > 0
        self._cache: dict[tuple, tuple] = {}
        # Shapes whose key cannot round-trip: eager for those, keep the rest.
        self._unsupported: set[tuple] = set()
        self._stats = {
            "calls": 0,
            "hits": 0,
            "captures": 0,
            "flushes": 0,
            "eager": 0,
            "peak_allocated": 0,
            "peak_reserved": 0,
        }

    def stats_snapshot(self) -> dict[str, int]:
        """Bounded cumulative telemetry for the graph cache."""
        return {**self._stats, "cache_size": len(self._cache)}

    def _record_peak(self) -> None:
        peak = _memory_peak(self.device)
        if peak is not None:
            self._stats["peak_allocated"] = max(self._stats["peak_allocated"], peak[0])
            self._stats["peak_reserved"] = max(self._stats["peak_reserved"], peak[1])

    def _call_graph_fn(self, args: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return self.graph_fn(args[0], args[1], args[6], args[2], args[3], args[4], args[5])

    def _eager(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._stats["eager"] += 1
        with torch.no_grad():
            result = self._call_graph_fn(inputs)
        return result, inputs[4], inputs[5]

    def _flush(self) -> None:
        """Retire every captured graph at once.

        The sync keeps a replay from being in flight when the graphs go, and
        the explicit ``reset()`` tears each one down here rather than whenever
        Python drops the last reference. Nothing process-wide is touched: the
        cuBLAS workspace is shared with graphs this wrapper does not own.
        """
        if not self._cache:
            return
        torch.accelerator.synchronize(self.device)
        for entry in self._cache.values():
            entry[2].reset()
        self._cache.clear()
        self._stats["flushes"] += 1
        logger.info("CFM graph cache flushed; stats=%s", self.stats_snapshot())

    def _disable(self, reason: str, key: tuple) -> None:
        logger.warning("Disabling CFM CUDA graphs (%s) for shape=%s; using eager", reason, key, exc_info=True)
        self.enabled = False
        self._flush()

    def _capture(self, key: tuple, inputs: tuple | None = None) -> tuple | None:
        """Capture a CUDA graph for the given key. Returns None on failure.

        ``inputs`` should be the real tensors for this key whenever they are
        available: the static buffers must be built from the values the graph
        will actually run with. Zero-filled placeholders are only a fallback --
        capturing with them bakes the placeholder branch into the graph (e.g. an
        attention mask that looks like "nothing is masked").
        """
        try:
            with torch.inference_mode(False), torch.no_grad():
                static_inputs = (
                    tuple(None if tensor is None else tensor.detach().clone() for tensor in inputs)
                    if inputs is not None
                    else _tensors_from_key(key)
                )
        except KeyError:
            # An unsupported dtype is a property of this shape alone, so run it
            # eager and keep the other shapes on graphs.
            logger.warning("CFM graph key carries an unsupported dtype: %s; using eager", key)
            self._unsupported.add(key)
            return None

        memory_before = _memory_snapshot(self.device)
        try:
            # Warmup runs the same kernels as the capture, so a fault here
            # leaves the same dirty capture-stream and pool state, and must be
            # handled the same way.
            current_stream = _graph_api(self.device).current_stream(self.device)
            warmup_stream = _graph_api(self.device).Stream(device=self.device)
            warmup_stream.wait_stream(current_stream)
            with _graph_api(self.device).stream(warmup_stream), torch.no_grad(), _graph_execution_context(self.device):
                for _ in range(3):
                    warmup_output = self._call_graph_fn(static_inputs)
            current_stream.wait_stream(warmup_stream)
            del warmup_output

            graph = _new_graph(self.device)
            with (
                torch.no_grad(),
                _graph_execution_context(self.device),
                pause_gc_during_capture(),
                _graph_api(self.device).graph(graph, pool=current_platform.get_global_graph_pool()),
            ):
                static_output = self._call_graph_fn(static_inputs)
        except Exception:
            # A failed capture can leave the capture stream current and the
            # allocator still routing into the graph pool, so there is no safe
            # way to keep capturing afterwards.
            _raise_npu_capture_failure(self)
            self._disable("capture failed", key)
            return None

        self._stats["captures"] += 1
        self._record_peak()
        logger.info(
            "Captured CFM device graph for shape %s (cache=%d/%d, stats=%s)%s",
            key,
            len(self._cache) + 1,
            self.max_graphs,
            self.stats_snapshot(),
            _format_memory_delta(memory_before, _memory_snapshot(self.device)),
        )
        return (static_inputs, static_output, graph)

    def replay(
        self,
        estimator_input: torch.Tensor,
        time_emb: torch.Tensor,
        cnn_cache: torch.Tensor,
        att_cache: torch.Tensor,
        cnn_out: torch.Tensor,
        att_out: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _check_graph_failure(self)
        inputs = (estimator_input, time_emb, cnn_cache, att_cache, cnn_out, att_out, attn_mask)
        self._stats["calls"] += 1

        if (
            not self.enabled
            or estimator_input.device.type not in {"cuda", "npu"}
            or _graph_api(self.device).is_current_stream_capturing()
        ):
            return self._eager(inputs)

        key = ("estimator_step",) + tuple(_tensor_signature(v) for v in inputs)
        if key in self._unsupported:
            return self._eager(inputs)
        entry = self._cache.get(key)

        if entry is None:
            if len(self._cache) >= self.max_graphs:
                self._flush()
            entry = self._capture(key, inputs)
            if entry is None:
                return self._eager(inputs)
            self._cache[key] = entry
        else:
            self._stats["hits"] += 1

        static_inputs, static_output, graph = entry
        # Skip write-only output buffers (indices 4=cnn_out, 5=att_out): the
        # captured graph overwrites both before they are read back.
        for idx in (0, 1, 2, 3, 6):
            static = static_inputs[idx]
            if static is not None:
                static.copy_(inputs[idx])
        graph.replay()
        return (
            static_output.detach().clone(),
            static_inputs[4].detach().clone(),
            static_inputs[5].detach().clone(),
        )


class SplitKVCFMGraphWrapper:
    """Per-shape CUDA graph for one DiT Euler step directly on split-K/V caches.

    Eliminates per-step ``_pack_att_cache`` / ``_unpack_att_cache`` copies and
    aliases ``static_att_in`` to ``static_att_out[..., frames:, :]`` so both
    ``blocks_forward_chunk_fused`` and ``_blocks_forward_chunk_ragged`` skip
    their internal history copy while halving per-graph cache VRAM. Supports
    both homogeneous and ragged (``valid_lengths``) overflow batches whose
    reference audio exceeds the preallocated ``AttSlotPool`` capacity.
    """

    def __init__(
        self,
        estimator: torch.nn.Module,
        body_fn: Callable[..., torch.Tensor],
        *,
        max_graphs: int = 16,
    ) -> None:
        self.estimator = estimator
        self.body_fn = body_fn
        self.max_graphs = int(max_graphs)
        parameter = next(estimator.parameters(), None)
        self.device = parameter.device if parameter is not None else torch.device("cpu")
        self.enabled = self.max_graphs > 0 and self.device.type == "cuda" and torch.version.hip is None
        self._capture_pool = None
        self._shared_att: dict[tuple, torch.Tensor] = {}
        self._last_replay_sig: tuple | None = None
        self._last_replay_refs: tuple[weakref.ref[torch.Tensor] | None, weakref.ref[torch.Tensor] | None] = (
            None,
            None,
        )
        self._cache: dict[tuple, tuple] = {}
        self._unsupported: set[tuple] = set()
        self._stats = {
            "calls": 0,
            "hits": 0,
            "captures": 0,
            "flushes": 0,
            "eager": 0,
            "peak_allocated": 0,
            "peak_reserved": 0,
        }

    def stats_snapshot(self) -> dict[str, int]:
        """Bounded cumulative telemetry for the split-KV step graph cache."""
        return {**self._stats, "cache_size": len(self._cache)}

    def _record_peak(self) -> None:
        peak = _memory_peak(self.device)
        if peak is not None:
            self._stats["peak_allocated"] = max(self._stats["peak_allocated"], peak[0])
            self._stats["peak_reserved"] = max(self._stats["peak_reserved"], peak[1])

    def _clear_reuse_state(self) -> None:
        self._last_replay_sig = None
        self._last_replay_refs = (None, None)

    def _flush(self) -> None:
        """Release this generation's private pool without retiring unrelated graphs."""
        self._capture_pool = None
        self._shared_att.clear()
        self._clear_reuse_state()
        if not self._cache:
            return
        torch.accelerator.synchronize(self.device)
        for entry in self._cache.values():
            entry[2].reset()
        self._cache.clear()
        self._stats["flushes"] += 1
        logger.info("Split-KV CFM step graph cache flushed; stats=%s", self.stats_snapshot())

    def _disable(self, reason: str, key: tuple) -> None:
        logger.warning("Disabling split-KV CFM CUDA graphs (%s) for shape=%s; using eager", reason, key, exc_info=True)
        self.enabled = False
        self._flush()

    @staticmethod
    def _normalize_lengths(
        valid_lengths: list[int] | tuple[int, ...] | torch.Tensor | None,
        rows: int,
        frames: int,
        device: torch.device,
    ) -> torch.Tensor:
        if valid_lengths is None:
            return torch.full((rows,), frames, dtype=torch.long, device=device)
        if isinstance(valid_lengths, torch.Tensor):
            lengths = valid_lengths.to(device=device, dtype=torch.long).reshape(-1)
            if lengths.numel() * 2 == rows:
                lengths = lengths.repeat(2)
            if lengths.numel() == rows:
                # Bound the fused CNN gather without synchronizing a device tensor.
                return lengths.clamp(0, frames)
        else:
            if any(n < 0 or n > frames for n in valid_lengths):
                raise ValueError("CFM lengths must lie within the current chunk")
            if len(valid_lengths) * 2 == rows:
                valid_lengths = (*valid_lengths, *valid_lengths)
            if len(valid_lengths) == rows:
                return index_to_device(valid_lengths, device)
        raise ValueError("Expected one CFM length per request or CFG row")

    def _eager(
        self,
        estimator_input: torch.Tensor,
        time_emb: torch.Tensor,
        cnn_cache: torch.Tensor,
        att_cache: torch.Tensor,
        cnn_out: torch.Tensor,
        att_out: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        lengths: torch.Tensor,
        modulation: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._clear_reuse_state()
        self._stats["eager"] += 1
        if att_out is None and att_cache.ndim >= 2:
            att_out = att_cache.new_empty(
                (
                    *att_cache.shape[:-2],
                    int(estimator_input.shape[-1]) + int(att_cache.shape[-2]),
                    int(att_cache.shape[-1]),
                )
            )
        with torch.no_grad():
            kwargs = {"modulation": modulation} if modulation is not None else {}
            result = self.body_fn(
                self.estimator,
                estimator_input,
                time_emb,
                attn_mask,
                cnn_cache,
                att_cache,
                cnn_out,
                att_out,
                lengths,
                **kwargs,
            )
        return result, cnn_out, att_out

    @staticmethod
    def _bucket_caps(frames: int, cached: int) -> tuple[int, int]:
        """Round ``(frames, cached)`` to coarse aligned graph buckets.

        ``q_cap=50`` matches steady 25-codec chunks with zero output gap while
        covering all shorter onset/terminal widths (``2..50``) in the same
        graph. The 56- and 58-frame terminal widths share the 58-frame bucket
        so both hit the precaptured terminal graph.
        """
        if frames <= 50:
            q_cap = 50
        elif frames <= 58:
            q_cap = 58
        else:
            q_cap = _align_up(frames, 16)
        total_cap = _align_up(q_cap + cached, 256)
        return q_cap, total_cap - q_cap

    @staticmethod
    def _fill_bucket_mask(
        static_mask: torch.Tensor,
        attn_mask: torch.Tensor | None,
        lengths: torch.Tensor,
        *,
        frames: int,
        cached: int,
        q_cap: int,
    ) -> None:
        static_mask.zero_()
        if attn_mask is None:
            keys = torch.arange(frames, device=lengths.device) < lengths[:, None]
            static_mask[:, :, :frames] = keys[:, None, :]
            if cached:
                static_mask[:, :, q_cap : q_cap + cached] = True
        else:
            static_mask[:, :frames, :frames].copy_(attn_mask[:, :, :frames])
            if cached:
                static_mask[:, :frames, q_cap : q_cap + cached].copy_(attn_mask[:, :, frames : frames + cached])
            static_mask.copy_(_pad_invalid_queries(static_mask, lengths))
        static_mask[:, :, 0] |= (lengths == 0)[:, None]

    @staticmethod
    def _stage_history(target: torch.Tensor, history: torch.Tensor, *, zero_tail: bool = True) -> None:
        """Keep masked values finite. Even a zero attention weight propagates a NaN in V."""
        cached = history.shape[-2]
        if cached:
            target[..., :cached, :].copy_(history)
        if zero_tail and cached < target.shape[-2]:
            target[..., cached:, :].zero_()

    @staticmethod
    def _graph_key(estimator_input, time_emb, cnn_cache, att_cache, q_cap, k_cap, modulation=None) -> tuple:
        """Only query and history widths vary within a bucket."""
        dev = estimator_input.device
        stream_id = int(torch.cuda.current_stream(dev).cuda_stream) if dev.type == "cuda" else 0
        amp_state = (
            (bool(torch.is_autocast_enabled("cuda")), torch.get_autocast_dtype("cuda"))
            if dev.type == "cuda"
            else (False, None)
        )
        return (
            "split_kv_estimator_step",
            *estimator_input.shape[:2],
            q_cap,
            k_cap,
            estimator_input.dtype,
            dev,
            stream_id,
            _tensor_signature(time_emb),
            _tensor_signature(cnn_cache),
            att_cache.shape[:-2],
            att_cache.shape[-1],
            att_cache.dtype,
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(torch.backends.cudnn.allow_tf32),
            torch.get_float32_matmul_precision(),
            amp_state,
            _tensor_signature(modulation) if modulation is not None else None,
        )

    def _alloc_att_buffer(self, att_cache: torch.Tensor, total_cap: int) -> tuple[torch.Tensor, tuple | None]:
        """Reuse a larger shared KV buffer across smaller buckets without moving captured addresses."""
        rows = int(att_cache.shape[2])
        shared_key = (
            att_cache.shape[:2],
            att_cache.shape[3],
            att_cache.shape[5],
            att_cache.dtype,
            att_cache.device,
        )
        existing = self._shared_att.get(shared_key)
        if existing is not None:
            if existing.shape[2] >= rows and existing.shape[4] >= total_cap:
                return existing[:, :, :rows, :, :total_cap, :], None
            return att_cache.new_empty((*att_cache.shape[:-2], total_cap, int(att_cache.shape[-1]))), None
        buf = att_cache.new_empty((*att_cache.shape[:-2], total_cap, int(att_cache.shape[-1])))
        return buf, shared_key

    def _capture(
        self,
        key: tuple,
        estimator_input: torch.Tensor,
        time_emb: torch.Tensor,
        cnn_cache: torch.Tensor,
        att_cache: torch.Tensor,
        attn_mask: torch.Tensor | None,
        lengths: torch.Tensor,
        *,
        q_cap: int,
        k_cap: int,
        modulation: torch.Tensor | None = None,
    ) -> tuple | None:
        self._clear_reuse_state()
        rows = int(estimator_input.shape[0])
        frames = int(estimator_input.shape[-1])
        total_cap = q_cap + k_cap
        cached = int(att_cache.shape[-2])
        memory_before = _memory_snapshot(self.device)
        new_shared_key: tuple | None = None
        try:
            with torch.inference_mode(False), torch.no_grad():
                static_est_in = estimator_input.new_zeros((rows, int(estimator_input.shape[1]), q_cap))
                static_est_in[:, :, :frames].copy_(estimator_input)
                static_time_emb = time_emb.detach().clone()
                static_cnn_in = cnn_cache.detach().clone()
                static_cnn_out = torch.empty_like(cnn_cache)
                # One buffer holds both history (tail) and output (full span) so the
                # fused/ragged attention bodies detect pointer+stride equality and
                # skip copying ``att_cache`` into ``att_out[..., q_cap:, :]``.
                static_att_out, new_shared_key = self._alloc_att_buffer(att_cache, total_cap)
                static_att_in = static_att_out[..., q_cap:, :]
                self._stage_history(static_att_in, att_cache, zero_tail=True)
                static_mask = torch.zeros((rows, q_cap, total_cap), dtype=torch.bool, device=self.device)
                static_lengths = lengths.detach().clone()
                static_mod = modulation.detach().clone() if modulation is not None else None
                self._fill_bucket_mask(
                    static_mask, attn_mask, static_lengths, frames=frames, cached=cached, q_cap=q_cap
                )
        except torch.OutOfMemoryError:
            self._disable("static buffer allocation failed", key)
            return None
        except Exception:
            logger.warning(
                "Failed to allocate split-KV CFM static buffers for shape %s; using eager", key, exc_info=True
            )
            self._unsupported.add(key)
            return None

        body_kwargs = {"modulation": static_mod} if static_mod is not None else {}
        try:
            current_stream = _graph_api(self.device).current_stream(self.device)
            warmup_stream = _graph_api(self.device).Stream(device=self.device)
            warmup_stream.wait_stream(current_stream)
            try:
                with (
                    _graph_api(self.device).stream(warmup_stream),
                    torch.no_grad(),
                    _graph_execution_context(self.device),
                ):
                    for _ in range(3):
                        self.body_fn(
                            self.estimator,
                            static_est_in,
                            static_time_emb,
                            static_mask,
                            static_cnn_in,
                            static_att_in,
                            static_cnn_out,
                            static_att_out,
                            static_lengths,
                            **body_kwargs,
                        )
            finally:
                current_stream.wait_stream(warmup_stream)

            graph = _new_graph(self.device)
            if self._capture_pool is None:
                self._capture_pool = _graph_api(self.device).graph_pool_handle()
            with (
                torch.no_grad(),
                _graph_execution_context(self.device),
                pause_gc_during_capture(),
                _graph_api(self.device).graph(graph, pool=self._capture_pool),
            ):
                static_output = self.body_fn(
                    self.estimator,
                    static_est_in,
                    static_time_emb,
                    static_mask,
                    static_cnn_in,
                    static_att_in,
                    static_cnn_out,
                    static_att_out,
                    static_lengths,
                    **body_kwargs,
                )
        except Exception:
            self._disable("capture failed", key)
            return None

        if new_shared_key is not None and new_shared_key not in self._shared_att:
            self._shared_att[new_shared_key] = static_att_out
        self._stats["captures"] += 1
        self._record_peak()
        logger.info(
            "Captured split-KV CFM step graph for shape %s (cache=%d/%d, stats=%s)%s",
            key,
            len(self._cache) + 1,
            self.max_graphs,
            self.stats_snapshot(),
            _format_memory_delta(memory_before, _memory_snapshot(self.device)),
        )
        statics = (
            static_est_in,
            static_time_emb,
            static_cnn_in,
            static_att_in,
            static_cnn_out,
            static_att_out,
            static_mask,
            static_lengths,
            static_mod,
        )
        return (statics, static_output, graph)

    def precapture_buckets(
        self,
        *,
        batch_sizes: Iterable[int],
        query_frames: int = 50,
        cached_frames: int = 974,
        in_channels: int,
        time_dim: int,
        cnn_shape_per_row: tuple[int, int, int],
        att_shape_per_row: tuple[int, int, int],
        dtype: torch.dtype,
        att_dtype: torch.dtype,
        modulation: torch.Tensor | None = None,
    ) -> int:
        """Capture common overflow shapes and return the number of new graphs retained."""
        if not self.enabled or self.device.type != "cuda":
            return 0
        before = len(self._cache)
        depth_cnn, cnn_ch, cnn_w = cnn_shape_per_row
        depth_att, heads, head_dim = att_shape_per_row
        q_cap, k_cap = self._bucket_caps(query_frames, cached_frames)
        for batch_size in batch_sizes:
            if len(self._cache) >= self.max_graphs:
                break
            rows = 2 * int(batch_size)
            try:
                est_in = torch.zeros((rows, in_channels, q_cap), device=self.device, dtype=dtype)
                time_emb = torch.zeros((rows, 1, time_dim), device=self.device, dtype=dtype)
                cnn_in = torch.zeros((depth_cnn, rows, cnn_ch, cnn_w), device=self.device, dtype=dtype)
                # _capture owns the full static KV buffer. Stage zeros from a scalar.
                att_in = torch.zeros((), device=self.device, dtype=att_dtype).expand(
                    depth_att, 2, rows, heads, k_cap, head_dim
                )
                key = self._graph_key(est_in, time_emb, cnn_in, att_in, q_cap, k_cap, modulation)
                if key in self._cache or key in self._unsupported:
                    continue
                lengths = torch.full((rows,), q_cap, dtype=torch.long, device=self.device)
                entry = self._capture(
                    key,
                    est_in,
                    time_emb,
                    cnn_in,
                    att_in,
                    None,
                    lengths,
                    q_cap=q_cap,
                    k_cap=k_cap,
                    modulation=modulation,
                )
            except torch.OutOfMemoryError:
                self._disable("precapture allocation failed", (rows, q_cap, k_cap))
                return 0
            if not self.enabled:
                return 0
            if entry is not None:
                self._cache[key] = entry
        return len(self._cache) - before

    def replay(
        self,
        estimator_input: torch.Tensor,
        time_emb: torch.Tensor,
        cnn_cache: torch.Tensor,
        att_cache: torch.Tensor,
        cnn_out: torch.Tensor,
        att_out: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        valid_lengths: list[int] | tuple[int, ...] | torch.Tensor | None = None,
        *,
        clone_outputs: bool = True,
        skip_att_output: bool = False,
        modulation: torch.Tensor | None = None,
        reuse_mask: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Borrow graph outputs until the next replay when cloning is disabled.

        With both borrowing and ``skip_att_output``, the third result is an
        unwritten placeholder (or ``None`` when ``att_out`` is omitted). The
        caller must discard it without reading it.
        """
        self._stats["calls"] += 1
        rows = int(estimator_input.shape[0])
        frames = int(estimator_input.shape[-1])
        lengths = self._normalize_lengths(valid_lengths, rows, frames, estimator_input.device)
        if (
            not self.enabled
            or estimator_input.device != self.device
            or cnn_cache.shape != cnn_out.shape
            or cnn_cache.dtype != cnn_out.dtype
            or att_cache.device != self.device
            or att_cache.ndim != 6
            or (
                att_out is not None
                and (att_cache.dtype != att_out.dtype or att_out.device != self.device or att_out.ndim != 6)
            )
            or (modulation is not None and modulation.device != self.device)
            or _graph_api(self.device).is_current_stream_capturing()
        ):
            return self._eager(
                estimator_input,
                time_emb,
                cnn_cache,
                att_cache,
                cnn_out,
                att_out,
                attn_mask,
                lengths,
                modulation,
            )

        cached = int(att_cache.shape[-2])
        if att_cache.shape[1:3] != (2, rows) or (
            att_out is not None and att_out.shape != (*att_cache.shape[:-2], frames + cached, att_cache.shape[-1])
        ):
            raise ValueError("Incompatible split-KV CFM history and output shapes")
        if attn_mask is not None and (
            attn_mask.dtype != torch.bool or attn_mask.shape != (rows, frames, frames + cached)
        ):
            raise ValueError("Expected a boolean CFM mask over the current chunk and history")
        q_cap, k_cap = self._bucket_caps(frames, cached)
        key = self._graph_key(estimator_input, time_emb, cnn_cache, att_cache, q_cap, k_cap, modulation)
        if key in self._unsupported:
            return self._eager(
                estimator_input,
                time_emb,
                cnn_cache,
                att_cache,
                cnn_out,
                att_out,
                attn_mask,
                lengths,
                modulation,
            )
        entry = self._cache.get(key)
        if entry is None:
            if len(self._cache) >= self.max_graphs:
                self._flush()
            entry = self._capture(
                key,
                estimator_input,
                time_emb,
                cnn_cache,
                att_cache,
                attn_mask,
                lengths,
                q_cap=q_cap,
                k_cap=k_cap,
                modulation=modulation,
            )
            if entry is None:
                return self._eager(
                    estimator_input,
                    time_emb,
                    cnn_cache,
                    att_cache,
                    cnn_out,
                    att_out,
                    attn_mask,
                    lengths,
                    modulation,
                )
            self._cache[key] = entry
        else:
            self._stats["hits"] += 1

        statics, static_output, graph = entry
        (
            static_est_in,
            static_time_emb,
            static_cnn_in,
            static_att_in,
            static_cnn_out,
            static_att_out,
            static_mask,
            static_lengths,
            static_mod,
        ) = statics
        mask_ver = None if attn_mask is None or attn_mask.is_inference() else attn_mask._version
        if isinstance(valid_lengths, torch.Tensor):
            lengths_ver = None if valid_lengths.is_inference() else valid_lengths._version
            lengths_sig: object = ("tensor", lengths_ver)
        elif valid_lengths is None:
            lengths_sig = None
        else:
            lengths_sig = tuple(valid_lengths)
        replay_sig = (key, frames, cached, attn_mask is not None, mask_ver, lengths_sig)
        last_mask_ref, last_len_ref = self._last_replay_refs
        same_mask = attn_mask is None if last_mask_ref is None else last_mask_ref() is attn_mask
        same_len = (
            not isinstance(valid_lengths, torch.Tensor) if last_len_ref is None else last_len_ref() is valid_lengths
        )
        # Inference tensors have no version counter.  They can still be mutated
        # in place, so never reuse a mask/length staging copy when either input
        # is an inference tensor.
        mutable_mask = attn_mask is None or not attn_mask.is_inference()
        mutable_lengths = not isinstance(valid_lengths, torch.Tensor) or not valid_lengths.is_inference()
        can_reuse = bool(
            reuse_mask
            and self._last_replay_sig == replay_sig
            and same_mask
            and same_len
            and mutable_mask
            and mutable_lengths
        )
        # Clear before mutating static inputs so an interrupted replay never poisons reuse.
        self._clear_reuse_state()

        static_est_in[:, :, :frames].copy_(estimator_input)
        if not can_reuse and frames < q_cap:
            static_est_in[:, :, frames:].zero_()
        if static_mod is not None:
            assert modulation is not None
            static_mod.copy_(modulation)
        else:
            static_time_emb.copy_(time_emb)
        static_cnn_in.copy_(cnn_cache)
        self._stage_history(static_att_in, att_cache, zero_tail=not can_reuse)
        if not can_reuse:
            static_lengths.copy_(lengths)
            self._fill_bucket_mask(static_mask, attn_mask, static_lengths, frames=frames, cached=cached, q_cap=q_cap)
        graph.replay()
        self._last_replay_sig = replay_sig
        self._last_replay_refs = (
            weakref.ref(attn_mask) if attn_mask is not None else None,
            weakref.ref(valid_lengths) if isinstance(valid_lengths, torch.Tensor) else None,
        )
        out_view = static_output[:, :, :frames]
        cnn_copy = static_cnn_out.detach().clone()
        if skip_att_output and not clone_outputs:
            return out_view, cnn_copy, att_out
        if frames == q_cap:
            att_view = static_att_out[..., : frames + cached, :]
            if clone_outputs:
                return out_view.detach().clone(), cnn_copy, att_view.detach().clone()
            return out_view, cnn_copy, att_view
        if att_out is None:
            att_out = att_cache.new_empty((*att_cache.shape[:-2], frames + cached, att_cache.shape[-1]))
        att_out[..., :frames, :].copy_(static_att_out[..., :frames, :])
        if cached:
            att_out[..., frames : frames + cached, :].copy_(static_att_out[..., q_cap : q_cap + cached, :])
        if clone_outputs:
            return out_view.detach().clone(), cnn_copy, att_out.detach().clone()
        return out_view, cnn_copy, att_out


def _zero_padded_cnn_cache(
    cnn_cache: torch.Tensor,
    estimator: torch.nn.Module,
    pad_frames: int,
) -> None:
    """Clear the cache positions that come from padded frames, in place.

    Each block's CNN cache holds the tail of its convolution output
    (``new_cnn_cache = x[..., -causal_padding[0]:]``, inside ``stepaudio2``),
    so when the padding sits at the chunk tail those positions are
    padding-derived and would otherwise become the next chunk's left context.
    Padding is at most ``pad_frames`` wide, so only the trailing positions that
    can come from it are cleared; the valid part of the window is kept.
    ``cnn_cache`` is indexed by block on its first axis.
    """
    blocks = getattr(estimator, "blocks", None)
    if pad_frames > 0 and blocks and len(blocks) == cnn_cache.shape[0]:
        width = int(cnn_cache.shape[-1])
        if width > 0 and all(
            hasattr(block, "conv")
            and hasattr(block.conv, "block")
            and len(block.conv.block) > 1
            and hasattr(block.conv.block[1], "causal_padding")
            and int(block.conv.block[1].causal_padding[0]) == width
            for block in blocks
        ):
            # _estimator_buffers packs equal-width blocks into one tensor.
            # Clear their shared tail with one write instead of one per block.
            cnn_cache[..., max(0, width - pad_frames) :] = 0.0
            return

    if blocks is not None:
        for index, block in enumerate(blocks):
            if index >= len(cnn_cache):
                break
            conv = getattr(block, "conv", None)
            conv_block = getattr(conv, "block", None) if conv is not None else None
            if conv_block is None or len(conv_block) <= 1 or not hasattr(conv_block[1], "causal_padding"):
                continue
            width = int(conv_block[1].causal_padding[0])
            if width <= 0:
                continue
            zero_from = max(0, width - pad_frames)
            if zero_from < width:
                cnn_cache[index][..., zero_from:] = 0.0


class WholeEulerExecutionArena:
    """Static staging buffers for Whole-Euler graphs, shared across graph entries.

    Time embeddings, CNN caches and speakers are allocated once per graph batch
    size. The attention caches dominate the arena (timesteps x depth x CFG x
    heads x frames, ~1.25 MiB per frame per request in fp32 on the shipped
    DiT), so there is exactly one attention cache storage: every graph, of
    every batch size and offset, takes a ``[:2B, ..., :frames]`` view of it.
    A graph's output cache is ``[current(query_cap) | cache(offset)]`` and its
    input cache is the ``cache`` part of that same view, so a block that
    attends over its output in place (``_attend_in_place``) finds the cache
    already there; upstream's block concatenates the cache it reads
    (``torch.cat([k, k_cache])``) before writing it back, which is safe on
    that aliasing too. Graphs replay one at a time on one stream and refill
    their inputs first, so the sharing across graphs is safe. Separate
    per-offset, per-batch or input/output storages each held another full copy.
    Small shape-keyed buffers (x, mu, cond, mask) stay per query width.
    """

    def __init__(
        self,
        estimator: torch.nn.Module,
        *,
        n_timesteps: int = 10,
        device: torch.device,
        dtype: torch.dtype,
        att_cache_dtype: torch.dtype = torch.float32,
        time_steps: list[torch.Tensor] | None = None,
    ) -> None:
        self.estimator = estimator
        self.n_timesteps = int(n_timesteps)
        self.device = device
        self.dtype = dtype
        self.att_cache_dtype = att_cache_dtype
        self.time_steps = list(time_steps) if time_steps is not None else []

        blocks = estimator.blocks
        self.depth = len(blocks)
        block0 = blocks[0]
        self.cnn_channels = int(block0.conv.in_channels + block0.conv.out_channels)
        self.cnn_width = int(block0.conv.block[1].causal_padding[0])
        self.heads = int(block0.attn.num_heads)
        # Attention storage is ``(n_t, depth, 2, 2 * B, heads, frames, head_dim)``:
        # dim 2 is the K/V half, so each half is fully contiguous for the op.
        self.head_dim = int(block0.attn.head_dim)

        # Static staging buffers, shared by every graph that stages the same shape.
        self._buffers: dict[tuple, torch.Tensor] = {}
        # The one attention cache storage; every graph takes a prefix view.
        self._att: torch.Tensor | None = None
        # Per-timestep modulation table shared by compatible DiT bodies.
        self._modulation: torch.Tensor | None = None

    def _buffer(self, name: str, shape: tuple[int, ...], new=torch.zeros, dtype: torch.dtype | None = None):
        key = (name, shape)
        buf = self._buffers.get(key)
        if buf is None:
            buf = new(shape, device=self.device, dtype=self.dtype if dtype is None else dtype)
            self._buffers[key] = buf
        return buf

    def get_time_embeddings(self, batch_size: int) -> torch.Tensor:
        key = ("time_embeddings", batch_size)
        t_emb = self._buffers.get(key)
        if t_emb is None:
            t_emb = torch.stack(
                [
                    self.estimator.t_embedder(self.time_steps[s].expand(2 * batch_size)).unsqueeze(1)
                    for s in range(self.n_timesteps)
                ],
                dim=0,
            )
            self._buffers[key] = t_emb
        return t_emb

    def get_modulation(self, modulation_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """``modulation_fn`` of each timestep's one-row time embedding, stacked; computed once for every graph."""
        if self._modulation is None:
            embed = self.estimator.t_embedder
            steps = [modulation_fn(embed(self.time_steps[s].expand(1)).unsqueeze(1)) for s in range(self.n_timesteps)]
            self._modulation = torch.stack(steps, dim=0)
        return self._modulation

    def _cnn_cache_shape(self, batch_size: int) -> tuple[int, ...]:
        return (self.n_timesteps, self.depth, 2 * batch_size, self.cnn_channels, self.cnn_width)

    def get_cnn_cache_in(self, batch_size: int) -> torch.Tensor:
        return self._buffer("cnn_in", self._cnn_cache_shape(batch_size))

    def get_cnn_cache_out(self, batch_size: int) -> torch.Tensor:
        return self._buffer("cnn_out", self._cnn_cache_shape(batch_size), new=torch.empty)

    def get_speakers_staging(self, batch_size: int, spk_dim: int) -> torch.Tensor:
        return self._buffer("speakers", (2 * batch_size, spk_dim))

    def get_x_staging(self, batch_size: int, channels: int, mel_width: int, *, dtype: torch.dtype) -> torch.Tensor:
        return self._buffer("x", (batch_size, channels, mel_width), dtype=dtype)

    def get_mu_staging(self, batch_size: int, channels: int, mel_width: int) -> torch.Tensor:
        return self._buffer("mu", (2 * batch_size, channels, mel_width))

    def get_cond_staging(self, batch_size: int, channels: int, mel_width: int) -> torch.Tensor:
        return self._buffer("cond", (2 * batch_size, channels, mel_width))

    def att_cache_fits(self, batch_size: int, frames: int) -> bool:
        """Whether a view of ``batch_size`` requests ending at frame ``frames`` fits the current storage."""
        storage = self._att
        return storage is not None and int(storage.shape[3]) >= 2 * batch_size and int(storage.shape[5]) >= frames

    def att_cache_view(
        self, batch_size: int, frames: int, *, start: int = 0, capacity: int = 0, rows: int = 0
    ) -> torch.Tensor:
        """``(n_t, depth, 2, 2B, heads, frames, head_dim)`` view of the shared cache storage.

        ``capacity`` frames and ``rows`` requests are reserved up front. A
        larger request replaces the storage. Graphs captured on the old one
        would keep it alive beside the new one, so
        ``WholeEulerCFMGraphWrapper._capture`` flushes them first.
        """
        storage = self._att
        frames = int(frames)
        end = int(start) + frames
        if not self.att_cache_fits(batch_size, end):
            old_rows = 0 if storage is None else int(storage.shape[3]) // 2
            old_frames = 0 if storage is None else int(storage.shape[5])
            storage = torch.zeros(
                self.n_timesteps,
                self.depth,
                2,
                2 * max(int(batch_size), int(rows), old_rows),
                self.heads,
                _align_up(max(end, int(capacity), old_frames, 1), _ATT_FRAME_ALIGN),
                self.head_dim,
                device=self.device,
                dtype=self.att_cache_dtype,
            )
            self._att = storage
        return storage[:, :, :, : 2 * batch_size, :, start:end, :]

    def get_mask_staging(self, batch_size: int, mel_width: int, total_len: int) -> torch.Tensor:
        return self._buffer("mask", (2 * batch_size, mel_width, total_len), new=torch.ones, dtype=torch.bool)

    def get_lengths_staging(self, batch_size: int) -> torch.Tensor:
        """Per-CFG-row valid query lengths read by a ragged graph body."""
        return self._buffer("lengths", (2 * batch_size,), dtype=torch.long)

    def att_bytes(self) -> int:
        """Device bytes of the shared attention cache storage."""
        storage = self._att
        return 0 if storage is None else storage.numel() * storage.element_size()

    def clear(self) -> None:
        self._buffers.clear()
        self._att = None
        self._modulation = None


class AttSlotPool:
    """Resident estimator attention caches, one slot per request, for Whole-Euler graphs."""

    def __init__(
        self, arena: WholeEulerExecutionArena, *, slots: int, frames: int, suffix: int, att_copy_max_bytes: int = 0
    ) -> None:
        """Slots shaped like ``arena``'s attention cache rows."""
        self.n_timesteps, self.depth = arena.n_timesteps, arena.depth
        self.heads, self.head_dim = arena.heads, arena.head_dim
        self.slots, self.frames, self.suffix = int(slots), int(frames), int(suffix)
        self.att_copy_max_bytes = att_copy_max_bytes
        self.device, self.dtype = arena.device, arena.att_cache_dtype
        # ``(n_t, depth, 2, 2 * slots, heads, frames, head_dim)``: the split
        # K/V layout of the arena storage, one slot per request holding its
        # CFG pair on the two physical rows ``2 * slot`` and ``2 * slot + 1``.
        shape = (self.n_timesteps, self.depth, 2, 2 * self.slots, self.heads, self.frames, self.head_dim)
        self.storage = torch.zeros(shape, device=self.device, dtype=self.dtype)
        # Lowest slot first (strict min-heap), so active streams pack into the
        # lowest prefix rows even after out-of-order request completions.
        self._free = list(range(self.slots))
        heapq.heapify(self._free)
        self._suffix_range_np = np.arange(self.suffix, dtype=np.int64)
        self._free_mask_scratch = np.ones(self.frames, dtype=bool)
        self._free_mask_scratch[: self.suffix] = False

    def rows(self) -> torch.Tensor:
        """``(n_t, depth, 2, 2 * slots, heads, frames, head_dim)``: split K/V, one row per request CFG half."""
        return self.storage

    @property
    def free_slots(self) -> int:
        return len(self._free)

    def bytes(self) -> int:
        return self.storage.numel() * self.storage.element_size()

    def fits(self, frames: int) -> bool:
        """Whether a logical cache of ``frames`` frames (after a chunk) fits one slot."""
        return self.suffix <= frames <= self.frames

    def adopt(self, cache: torch.Tensor) -> "ResidentAttCache | None":
        """A slot holding the logical cache; ``None`` when the pool is full."""
        if cache.ndim != 7:
            raise ValueError(f"expected a (n_t, depth, 2, 2, H, L, D) split K/V cache, got {tuple(cache.shape)}")
        frames = int(cache.shape[5])
        if not self._free or not self.fits(frames):
            return None
        slot = heapq.heappop(self._free)
        streaming = frames - self.suffix
        _copy_frame_segments(
            self.storage[:, :, :, 2 * slot : 2 * slot + 2],
            cache,
            [(streaming, self.suffix), (0, streaming)],
            max_copy_bytes=self.att_copy_max_bytes,
        )
        return ResidentAttCache(self, slot, list(range(self.suffix, self.suffix + streaming)))


class ResidentAttCache:
    """A request's estimator attention cache resident in an ``AttSlotPool`` slot.

    Stands in for the logical ``(n_t, depth, 2, 2, heads, L, head_dim)`` tensor -- the
    request's CFG pair on the split K/V layout. The slot returns to the pool when the
    handle is collected; work queued on it before then runs first (one stream).
    """

    __slots__ = ("pool", "slot", "layout", "__weakref__")

    def __init__(self, pool: AttSlotPool, slot: int, layout: list[int]) -> None:
        self.pool = pool
        self.slot = slot
        self.layout = layout
        weakref.finalize(self, heapq.heappush, pool._free, slot)

    @property
    def shape(self) -> torch.Size:
        pool = self.pool
        return torch.Size(
            (pool.n_timesteps, pool.depth, 2, 2, pool.heads, len(self.layout) + pool.suffix, pool.head_dim)
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.pool.dtype

    @property
    def device(self) -> torch.device:
        return self.pool.device

    def physical_frames(self) -> list[int]:
        """The physical frame of every logical frame, in logical order."""
        return [*self.layout, *range(self.pool.suffix)]

    def materialize(self) -> torch.Tensor:
        """The logical cache as a tensor of its own."""
        index = index_to_device(self.physical_frames(), self.pool.device)
        return self.pool.storage[:, :, :, 2 * self.slot : 2 * self.slot + 2].index_select(5, index)


class SegmentedAttCache:
    def __init__(self, parts: tuple[torch.Tensor, ...], *, max_copy_bytes: int = 0) -> None:
        self.parts = parts
        self.max_copy_bytes = max_copy_bytes
        first = parts[0]
        self.shape = torch.Size((*first.shape[:-2], sum(part.shape[-2] for part in parts), first.shape[-1]))
        self.dtype = first.dtype
        self.device = first.device

    def frames(self, start: int, length: int) -> tuple[torch.Tensor, ...]:
        parts = []
        for part in self.parts:
            width = int(part.shape[-2])
            if start < width:
                take = min(length, width - start)
                parts.append(part[..., start : start + take, :])
                length -= take
                if length == 0:
                    break
            start = max(0, start - width)
        return tuple(parts)

    def copy_to(self, target: torch.Tensor, *, step: int | None = None) -> None:
        offset = 0
        for part in self.parts:
            end = offset + int(part.shape[-2])
            source = part if step is None else part[step : step + 1]
            _copy_attention_cache(target[..., offset:end, :], source, max_copy_bytes=self.max_copy_bytes)
            offset = end

    def materialize(self) -> torch.Tensor:
        target = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        self.copy_to(target)
        return target

    @classmethod
    def from_replay(
        cls,
        old: "torch.Tensor | SegmentedAttCache",
        source: torch.Tensor,
        segments: list[tuple[int, int]],
        mel_width: int,
        query_cap: int,
        *,
        max_copy_bytes: int,
    ) -> "SegmentedAttCache":
        history = old if isinstance(old, cls) else cls((old,), max_copy_bytes=max_copy_bytes)
        parts = []
        for start, length in segments:
            end = start + length
            if start < mel_width:
                current = source[..., start : min(end, mel_width), :]
                owned = torch.empty(current.shape, dtype=current.dtype, device=current.device)
                _copy_attention_cache(owned, current, max_copy_bytes=history.max_copy_bytes)
                parts.append(owned)
            if end > query_cap:
                parts.extend(history.frames(max(start, query_cap) - query_cap, end - max(start, query_cap)))
        return cls(tuple(parts), max_copy_bytes=history.max_copy_bytes)


class PromptBackedAttCache:
    """Immutable history while generated frames and the original prompt still fit without trimming."""

    def __init__(self, prompt: torch.Tensor, chunks: tuple[torch.Tensor, ...], frames: int):
        self.prompt = prompt
        self.chunks = chunks
        self.shape = torch.Size((*prompt.shape[:-2], frames, prompt.shape[-1]))

    @property
    def dtype(self):
        return self.prompt.dtype

    @property
    def device(self):
        return self.prompt.device

    def spans(self):
        yield from self.chunks
        yield self.prompt

    def materialize(self):
        return torch.cat(list(self.spans()), dim=-2)

    def data_ptr(self):
        return self.prompt.data_ptr()

    @classmethod
    def prepend(cls, old, current):
        prompt = old.prompt if isinstance(old, cls) else old
        chunks = old.chunks if isinstance(old, cls) else ()
        chunk = torch.empty(current.shape, dtype=current.dtype, device=current.device)
        _copy_attention_cache(chunk, current)
        return cls(prompt, (chunk, *chunks), old.shape[-2] + current.shape[-2])


class StreamingAttCache:
    """Request-owned KV history with the newest prefix in a ring and the oldest suffix fixed.

    The DiT prepends each chunk and retains the first P and last S frames.
    Moving the head writes just the new frames. Capacity remains P + S,
    the same allocation as the dense CUDA arena path.
    """

    def __init__(self, old: torch.Tensor, keep: tuple[int, int]):
        self.capacity, self.suffix = keep
        self.head = 0
        self.recent = int(old.shape[-2]) - self.suffix
        self.storage = old.new_empty((*old.shape[:-2], sum(keep), old.shape[-1]))
        if self.recent:
            _copy_attention_cache(self.storage[..., : self.recent, :], old[..., : self.recent, :])
        if self.suffix:
            _copy_attention_cache(self.storage[..., self.capacity :, :], old[..., self.recent :, :])

    @classmethod
    def from_trimmed_graph(cls, source, keep, segments):
        """Promote a growing prompt history using the graph's already ordered output."""
        ring = cls.__new__(cls)
        ring.capacity, ring.suffix = keep
        ring.head = 0
        ring.recent = ring.capacity
        ring.storage = source.new_empty((*source.shape[:-2], sum(keep), source.shape[-1]))
        _copy_frame_segments(ring.storage, source, segments)
        return ring

    @property
    def shape(self):
        return torch.Size((*self.storage.shape[:-2], self.recent + self.suffix, self.storage.shape[-1]))

    @property
    def device(self):
        return self.storage.device

    @property
    def dtype(self):
        return self.storage.dtype

    def spans(self):
        first = min(self.recent, self.capacity - self.head)
        if first:
            yield self.storage[..., self.head : self.head + first, :]
        if self.recent > first:
            yield self.storage[..., : self.recent - first, :]
        if self.suffix:
            yield self.storage[..., self.capacity :, :]

    def materialize(self):
        return torch.cat(list(self.spans()), dim=-2)

    def data_ptr(self):
        return self.storage.data_ptr()

    def prepend(self, current: torch.Tensor):
        count = min(int(current.shape[-2]), self.capacity)
        self.head = (self.head - count) % self.capacity
        first = min(count, self.capacity - self.head)
        if first:
            _copy_attention_cache(self.storage[..., self.head : self.head + first, :], current[..., :first, :])
        if count > first:
            _copy_attention_cache(self.storage[..., : count - first, :], current[..., first:count, :])
        self.recent = min(self.recent + count, self.capacity)


def _materialize_att_rows(rows: list, *, keep_streaming: bool = False, keep_segmented: bool = False) -> list:
    types: tuple[type, ...] = (ResidentAttCache,)
    if not keep_streaming:
        types += (StreamingAttCache, PromptBackedAttCache)
    if not keep_segmented:
        types += (SegmentedAttCache,)
    return [row.materialize() if isinstance(row, types) else row for row in rows]


def _pack_att_cache(att: object) -> object:
    """``(depth, 2, N, H, T, D)`` split K/V pairs -> upstream ``(depth, N, H, T, 2D)``.

    The fused/ragged bodies keep K and V in a leading ``2`` so a layer slice is
    one contiguous pair; upstream ``blocks_forward_chunk`` (and the NPU attention
    patch) instead expects the ``[K | V]`` packed slice per layer. ``None`` and
    the ``[None] * depth`` placeholder of a cold start pass through untouched;
    every other shape is a layout mismatch and fails loudly here instead of
    reaching the upstream ``cat`` and failing there.
    """
    if att is None:
        return None
    if isinstance(att, (list, tuple)):
        if all(row is None for row in att):
            return att
        culprit = next(row for row in att if row is not None)
        raise TypeError(
            "_pack_att_cache expects one split K/V tensor per step or a list of "
            f"None placeholders, got a {type(att).__name__} of {type(culprit).__name__}"
        )
    if not isinstance(att, torch.Tensor):
        raise TypeError(f"_pack_att_cache expects a tensor or None, got {type(att).__name__}")
    if att.ndim != 6:
        raise ValueError(
            "_pack_att_cache expects a (depth, 2, batch, heads, frames, head_dim) "
            f"split K/V cache, got shape {tuple(att.shape)}"
        )
    return torch.cat((att[:, 0], att[:, 1]), dim=-1)


def _packed_att_buffer(att: torch.Tensor) -> torch.Tensor:
    """Empty upstream-layout cache buffer with the frames of a split buffer."""
    depth, _, batch, heads, frames, head_dim = att.shape
    return att.new_empty((depth, batch, heads, frames, 2 * head_dim))


def _unpack_att_cache(packed: torch.Tensor, att: torch.Tensor) -> None:
    """Copy an upstream ``[K | V]`` cache back into the split K/V buffer."""
    width = int(packed.shape[-1]) // 2
    att[:, 0].copy_(packed[..., :width])
    att[:, 1].copy_(packed[..., width:])


class _WholeEulerStatics(NamedTuple):
    """A Whole-Euler graph's static inputs (``lengths`` only with a ragged body)."""

    x: torch.Tensor
    mu_cfg: torch.Tensor
    speakers_cfg: torch.Tensor
    cond_cfg: torch.Tensor
    cnn_cache: torch.Tensor
    att_cache: torch.Tensor
    attn_mask: torch.Tensor
    time_embeddings: torch.Tensor
    lengths: torch.Tensor | None
    # (n_timesteps, ...) per-timestep modulation for a body that takes it.
    modulation: torch.Tensor | None = None
    # Slot-pool graphs: each row's pool row, and the pool frame each query writes (-1: none).
    slot_rows: torch.Tensor | None = None
    slot_positions: torch.Tensor | None = None


class WholeEulerCFMGraphWrapper:
    """Per-shape CUDA graph capture/replay for the entire 10-step CFM Euler ODE solver.

    Captures all 10 iterations of:
    (time embedding -> in_proj -> DiT blocks -> final layer -> CFG combination -> Euler step)
    into a single CUDA Graph replay.

    Replaces 10 separate step-level graph replays and 30 Python clones per chunk
    with a single graph replay, reducing CPU launch overhead and eliminating host-device
    synchronization bubbles during high concurrency.

    A graph must hold all 10 timesteps' attention caches in static buffers,
    ten times what one step-level graph holds, so memory is the constraint:
    graphs exist for the powers of two up to ``micro_batch_size``, all of them
    share the one attention cache storage of ``WholeEulerExecutionArena``
    (sized for ``micro_batch_size`` requests), and larger batches run as a
    sequence of micro-batch replays that copy each request's cache in and out
    of that storage directly.
    """

    def __init__(
        self,
        estimator: torch.nn.Module,
        *,
        n_timesteps: int = 10,
        inference_cfg_rate: float = 0.7,
        att_cache_dtype: torch.dtype = torch.float32,
        max_graphs: int = 32,
        max_serial_batch: int | None = None,
        max_graph_batch: int | None = None,
        micro_batch_size: int = 4,
        query_bucket_frames: int | tuple[int, ...] | None = None,
        pad_max_rows: int | None = None,
        ragged_body: Callable[..., torch.Tensor] | None = None,
        offset_bucket_frames: int = 0,
        modulation_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        segmented_att_copy_max_bytes: int = 0,
        att_slots: int = 0,
        row_offsets: bool = False,
        att_copy_max_bytes: int = 0,
        max_companions: int = 3,
        slot_pool_min_query_frames: int = 200,
        extra_graph_batches: Sequence[int] = (),
    ) -> None:
        """``ragged_body(estimator, input, t_emb, mask, cnn, att, cnn_out, att_out, lengths)``
        replaces ``estimator.blocks_forward_chunk`` in the captured solve when
        given: it takes each row's valid query length as a ``(2B,)`` tensor and
        writes that row's exact CNN cache (``_blocks_forward_chunk_ragged``).
        It lets one graph solve rows of different lengths, and lets a padded
        query axis keep the CNN cache the unpadded solve would produce instead
        of zeroing it.

        ``query_bucket_frames`` is one capture width or several
        (``_capture_query_width``); ``offset_bucket_frames`` > 1 snaps cache
        lengths onto a grid (``_capture_offset``); ``modulation_fn`` gives a
        compatible bodies their per-timestep table. ``att_slots`` > 0 keeps request
        caches resident in an ``AttSlotPool``: streaming chunks replay graphs
        keyed by batch and width alone, with no cache copies, and with
        ``row_offsets`` rows of different cache lengths share one replay.
        """
        self.estimator = estimator
        self.ragged_body = ragged_body
        self.segmented_att_copy_max_bytes = segmented_att_copy_max_bytes
        self.modulation_fn = modulation_fn if ragged_body is not None else None
        self.n_timesteps = int(n_timesteps)
        self.inference_cfg_rate = float(inference_cfg_rate)
        self.att_cache_dtype = att_cache_dtype
        self.att_copy_max_bytes = att_copy_max_bytes
        self.max_graphs = int(max_graphs)
        # The capture widths, narrowest first (``_capture_query_width``); the widest sizes the arena.
        if isinstance(query_bucket_frames, (tuple, list)):
            self.query_widths = tuple(sorted({int(w) for w in query_bucket_frames if int(w) > 1}))
            self.query_bucket_frames = self.query_widths[-1] if self.query_widths else 0
        else:
            self.query_bucket_frames = int(query_bucket_frames or 0)
            self.query_widths = (self.query_bucket_frames,) if self.query_bucket_frames > 1 else ()
        self._tail_query_width = 0
        self.offset_bucket_frames = int(offset_bucket_frames)
        self.micro_batch_size = 4 if micro_batch_size is None else int(micro_batch_size)
        self._extra_graph_batches = tuple(
            sorted({int(b) for b in extra_graph_batches if 1 < int(b) < self.micro_batch_size})
        )
        # ``max_serial_batch`` only caps the default ``max_graph_batch``.
        if max_graph_batch is None:
            if max_serial_batch is not None and max_serial_batch < self.micro_batch_size:
                self.max_graph_batch = int(max_serial_batch)
            else:
                self.max_graph_batch = 16
        else:
            self.max_graph_batch = int(max_graph_batch)
        if pad_max_rows is None:
            # With padded rows zero-masked (0 key tiles in cfm_attention), a single
            # power-of-two replay (e.g., B=9..15 inside B=16) beats splitting into 2 replays.
            pad_max_rows = max(0, self.micro_batch_size // 2 - 1) if self.micro_batch_size >= 4 else 0
        self.pad_max_rows = max(0, int(pad_max_rows))
        # Largest steady cache length a caller announced; sizes the arena storage.
        self._att_capacity = 0
        self._reserved_frames = 0
        parameter = next(estimator.parameters(), None)
        if parameter is not None:
            self.device = parameter.device
            self.dtype = parameter.dtype
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.dtype = torch.float32

        self.enabled = self.max_graphs > 0 and self.device.type in {"cuda", "npu"}
        self._cache: dict[tuple, tuple] = {}
        self._capture_key_masks: dict[tuple, torch.Tensor] = {}
        self._unsupported: set[tuple] = set()
        self._stats = {
            "calls": 0,
            "hits": 0,
            "captures": 0,
            "flushes": 0,
            "eager": 0,
            "slot_replays": 0,
            "peak_allocated": 0,
            "peak_reserved": 0,
        }

        self.timeline, self.dt_steps = _euler_timeline(self.n_timesteps, self.device, self._euler_dtype)
        time_inputs = self.timeline.to(dtype=self.dtype)
        self.time_steps = [time_inputs[i] for i in range(self.n_timesteps)]
        arena_args = {
            "estimator": self.estimator,
            "n_timesteps": self.n_timesteps,
            "device": self.device,
            "dtype": self.dtype,
            "att_cache_dtype": self.att_cache_dtype,
            "time_steps": self.time_steps,
        }
        self.arena = WholeEulerExecutionArena(**arena_args)
        # Resident request caches (``AttSlotPool``), sized once the prompt
        # length is known; their graphs and staging buffers are kept apart
        # from the arena's so an arena flush never retires them.
        self.att_slots = int(att_slots) if ragged_body is not None and modulation_fn is not None else 0
        self.slot_pool_min_query_frames = max(0, int(slot_pool_min_query_frames))
        self.slot_pool: AttSlotPool | None = None
        self.npu_mixed_history = False
        self.row_offsets = bool(row_offsets) and self.att_slots > 0
        self._slot_arena = WholeEulerExecutionArena(**arena_args)
        self._slot_graphs: dict[tuple, tuple] = {}
        self._companions = []
        self._max_companions = max(0, int(max_companions))
        self._capture_stream = None
        self._capture_pool = None
        self._slot_index_host_ring = [PinnedHostBuffer() for _ in range(16)]
        self._slot_index_host_cursor = 0
        self._slot_lengths_stager = DeviceStager(dtype=torch.int64, slots=32, group=8, capacity=256)
        self._ragged_accepts_qi = False
        if self.ragged_body is not None:
            try:
                sig = inspect.signature(self.ragged_body)
                self._ragged_accepts_qi = "query_invariant_mask" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                self._ragged_accepts_qi = False

    def stats_snapshot(self) -> dict[str, int]:
        """Bounded cumulative telemetry for the graph cache."""
        companion_entries = sum(len(peer._cache) for peer in self._companions)
        return {**self._stats, "cache_size": len(self._cache) + len(self._slot_graphs) + companion_entries}

    def _record_peak(self) -> None:
        peak = _memory_peak(self.device)
        if peak is not None:
            self._stats["peak_allocated"] = max(self._stats["peak_allocated"], peak[0])
            self._stats["peak_reserved"] = max(self._stats["peak_reserved"], peak[1])

    @staticmethod
    def _retire(graphs: dict[tuple, tuple]) -> None:
        for entry in graphs.values():
            entry[4].reset()
        graphs.clear()

    def _flush(self) -> None:
        """Retire every captured graph at once."""
        torch.accelerator.synchronize(self.device)
        if self._cache:
            self._retire(self._cache)
            self._stats["flushes"] += 1
            logger.info("Whole-Euler CFM graph cache flushed; stats=%s", self.stats_snapshot())
        self.arena.clear()
        self._release_companions()
        self._reserved_frames = 0

    def _disable(self, reason: str, key: tuple) -> None:
        logger.warning(
            "Disabling Whole-Euler CFM CUDA graphs (%s) for shape=%s; using step/eager fallback",
            reason,
            key,
            exc_info=True,
        )
        self.enabled = False
        self._flush()
        self._retire(self._slot_graphs)
        self._slot_arena.clear()
        self.slot_pool = None
        self._capture_key_masks.clear()

    @property
    def _euler_dtype(self) -> torch.dtype:
        # Keep the solver state and step sizes in FP32 for the FP16 Ascend DiT.
        return torch.float32 if self.device.type == "npu" and self.dtype == torch.float16 else self.dtype

    def _run_euler_loop(
        self,
        statics: _WholeEulerStatics,
        out_cnn_cache: torch.Tensor,
        out_att_cache: torch.Tensor,
        *,
        batch_size: int,
        query_invariant_mask: bool = False,
    ) -> torch.Tensor:
        cur_x = statics.x
        width = int(statics.mu_cfg.shape[2])
        # A slot-pool graph attends to the pool in place: no cache goes in.
        slotted = statics.slot_rows is not None
        no_cache = [None] * len(self.estimator.blocks)
        mixed_precision = self._euler_dtype != self.dtype
        c_x = int(cur_x.shape[1])
        c_mu = int(statics.mu_cfg.shape[1])
        c_spk = int(statics.speakers_cfg.shape[1])
        c_cond = int(statics.cond_cfg.shape[1])
        total_c = c_x + c_mu + c_spk + c_cond
        pack_kernel = (
            _get_fused_euler_update_pack_kernel()
            if (
                batch_size >= 2
                and not mixed_precision
                and statics.lengths is not None
                and cur_x.is_cuda
                and torch.version.hip is None
                and cur_x.dtype == torch.float32
                and cur_x.is_contiguous()
                and 0 < c_x <= 128
                and width > 0
            )
            else None
        )
        if pack_kernel is not None:
            # Clone initial x so the in-place Euler update never mutates statics.x.
            cur_x = cur_x.clone()
            est_in_cl = cur_x.new_empty((2 * batch_size, width, total_c))
            x_t = cur_x.transpose(1, 2)
            est_in_cl[:batch_size, :, :c_x].copy_(x_t)
            est_in_cl[batch_size:, :, :c_x].copy_(x_t)
            est_in_cl[:, :, c_x : c_x + c_mu].copy_(statics.mu_cfg.transpose(1, 2))
            est_in_cl[:, :, c_x + c_mu : c_x + c_mu + c_spk].copy_(
                statics.speakers_cfg.unsqueeze(1).expand(-1, width, -1)
            )
            est_in_cl[:, :, c_x + c_mu + c_spk :].copy_(statics.cond_cfg.transpose(1, 2))
            est_in_view = est_in_cl.transpose(1, 2)
            block_c = 1 << (c_x - 1).bit_length()
            if block_c < 16:
                block_c = 16
            c_cond_f = 1.0 + self.inference_cfg_rate
            c_uncond_f = self.inference_cfg_rate
            last_step = self.n_timesteps - 1
            for step in range(self.n_timesteps):
                dt = self.dt_steps[step]
                args = (
                    est_in_view,
                    statics.time_embeddings[step],
                    statics.attn_mask,
                    statics.cnn_cache[step],
                    no_cache if slotted else statics.att_cache[step],
                    out_cnn_cache[step],
                    out_att_cache[step],
                )
                assert self.ragged_body is not None
                kwargs: dict[str, object] = (
                    {} if statics.modulation is None else {"modulation": statics.modulation[step]}
                )
                if slotted:
                    kwargs["slots"] = (statics.slot_rows, statics.slot_positions)
                if query_invariant_mask and self._ragged_accepts_qi:
                    kwargs["query_invariant_mask"] = True
                estimate = self.ragged_body(self.estimator, *args, statics.lengths, **kwargs)
                if (
                    estimate.is_cuda
                    and estimate.device == cur_x.device
                    and estimate.dtype == torch.float32
                    and tuple(estimate.shape) == (2 * batch_size, c_x, width)
                ):
                    est_is_transposed = not estimate.is_contiguous() and estimate.stride() == (width * c_x, 1, c_x)
                    if not est_is_transposed and not estimate.is_contiguous():
                        estimate = estimate.contiguous()
                    with torch.accelerator.device_index(cur_x.device.index):
                        pack_kernel[(batch_size * width,)](
                            cur_x,
                            estimate,
                            est_in_cl,
                            batch_size,
                            c_x,
                            width,
                            total_c,
                            dt,
                            c_cond_f,
                            c_uncond_f,
                            write_pack=(step < last_step),
                            block_c=block_c,
                            est_is_transposed=est_is_transposed,
                            num_warps=4,
                        )
                else:
                    cur_x = _euler_step(cur_x, estimate, dt, self.inference_cfg_rate, batch_size)
                    if step < last_step:
                        x_t = cur_x.transpose(1, 2)
                        est_in_cl[:batch_size, :, :c_x].copy_(x_t)
                        est_in_cl[batch_size:, :, :c_x].copy_(x_t)
            return cur_x

        for step in range(self.n_timesteps):
            dt = self.dt_steps[step]
            model_x = cur_x.to(dtype=self.dtype) if mixed_precision else cur_x
            x_cfg = torch.cat((model_x, model_x), dim=0)
            speaker_features = statics.speakers_cfg.unsqueeze(-1).expand(-1, -1, width)
            estimator_input = torch.cat((x_cfg, statics.mu_cfg, speaker_features, statics.cond_cfg), dim=1)
            args = (
                estimator_input,
                statics.time_embeddings[step],
                statics.attn_mask,
                statics.cnn_cache[step],
                no_cache if slotted else statics.att_cache[step],
                out_cnn_cache[step],
                out_att_cache[step],
            )
            if statics.lengths is not None:
                assert self.ragged_body is not None
                kwargs = {} if statics.modulation is None else {"modulation": statics.modulation[step]}
                if slotted:
                    kwargs["slots"] = (statics.slot_rows, statics.slot_positions)
                if query_invariant_mask and self._ragged_accepts_qi:
                    kwargs["query_invariant_mask"] = True
                estimate = self.ragged_body(self.estimator, *args, statics.lengths, **kwargs)
            elif slotted:
                estimate = self.estimator.blocks_forward_chunk(*args)
            else:
                # Upstream walks the layers itself and needs the ``[K | V]``
                # packed cache, while the kept buffers are split by K/V half;
                # pack in and unpack the result back (captured with the graph).
                packed_out = _packed_att_buffer(out_att_cache[step])
                estimate = self.estimator.blocks_forward_chunk(
                    estimator_input,
                    statics.time_embeddings[step],
                    statics.attn_mask,
                    statics.cnn_cache[step],
                    _pack_att_cache(statics.att_cache[step]),
                    out_cnn_cache[step],
                    packed_out,
                )
                _unpack_att_cache(packed_out, out_att_cache[step])

            if mixed_precision:
                estimate = estimate.float()
            cur_x = _euler_step(cur_x, estimate, dt, self.inference_cfg_rate, batch_size)

        return cur_x

    def _graph_batches(self) -> list[int]:
        """Native graph batch sizes: powers of two plus optional intermediate buckets up to ``micro_batch_size``."""
        sizes = []
        size = 1
        while size < self.micro_batch_size:
            sizes.append(size)
            size *= 2
        sizes.append(self.micro_batch_size)
        extra = getattr(self, "_extra_graph_batches", ())
        if extra:
            sizes = sorted({*sizes, *(b for b in extra if 1 < b < self.micro_batch_size)})
        return sizes

    def _plan_groups(self, batch_size: int) -> list[tuple[int, int]]:
        """``(graph_batch, rows)`` replays that cover ``batch_size`` requests.

        Larger batches run whole micro-batches. The remainder takes the smallest
        native size that holds it if that pads at most ``pad_max_rows`` rows
        (the padded rows are ignored), and otherwise the largest native size
        below it, repeating on what is left. On a saturated device a small
        graph's replay costs well over its share of a larger one, so a padded
        row is cheaper than a further replay.
        """
        sizes = self._graph_batches()
        largest = max(sizes)
        groups: list[tuple[int, int]] = []
        remainder = batch_size
        while remainder >= largest:
            groups.append((largest, largest))
            remainder -= largest
        while remainder > 0:
            up = next(size for size in sizes if size >= remainder)
            if up - remainder <= self.pad_max_rows:
                groups.append((up, remainder))
                break
            down = max(size for size in sizes if size <= remainder)
            groups.append((down, down))
            remainder -= down
        return groups

    @staticmethod
    def _fill_static_inputs(
        statics: _WholeEulerStatics,
        *,
        graph_batch: int,
        start: int,
        stop: int,
        x: torch.Tensor,
        mu_cfg: torch.Tensor,
        speakers_cfg: torch.Tensor,
        cond_cfg: torch.Tensor,
        attn_mask: torch.Tensor,
        cnn_cache: torch.Tensor | None,
        att_cache: torch.Tensor | None,
        att_rows: list[torch.Tensor] | None,
        offset: int,
        lengths: torch.Tensor | int | None = None,
        att_copy_max_bytes: int = 0,
    ) -> None:
        """Copy requests ``start:stop`` into a graph's static inputs.

        CFG inputs are stacked ``[cond x B | uncond x B]``; ``unflatten`` into
        ``(2, B)`` moves both halves of a request range with one copy. Rows past
        ``stop - start`` belong to a padded replay and keep whatever finite
        values they held: DiT rows never mix, so their output is simply dropped.
        ``lengths`` is the ragged body's per-row lengths, or one for every row.
        Padded rows get length 0: every query width shares the buffer, and a
        wider replay's length would index past this one's causal history.
        """
        batch_size = int(x.shape[0])
        rows = stop - start
        statics.x[:rows].copy_(x[start:stop])
        pairs = [
            (statics.mu_cfg, mu_cfg),
            (statics.speakers_cfg, speakers_cfg),
            (statics.attn_mask, attn_mask),
        ]
        if cond_cfg is None:
            statics.cond_cfg.zero_()
        else:
            pairs.append((statics.cond_cfg, cond_cfg))
        if statics.lengths is not None:
            assert lengths is not None
            if isinstance(lengths, int):
                statics.lengths.fill_(lengths)
            else:
                if rows < graph_batch:
                    statics.lengths.zero_()
                pairs.append((statics.lengths, lengths))
        for static, value in pairs:
            static.unflatten(0, (2, graph_batch))[:, :rows].copy_(value.unflatten(0, (2, batch_size))[:, start:stop])
        if rows < graph_batch:
            # Clear stale mask bits on padded rows so key_tile_end skips all K/V tiles.
            statics.attn_mask.unflatten(0, (2, graph_batch))[:, rows:].zero_()
        if cnn_cache is None:
            statics.cnn_cache.zero_()
        else:
            statics.cnn_cache.unflatten(2, (2, graph_batch))[:, :, :, :rows].copy_(
                cnn_cache.unflatten(2, (2, batch_size))[:, :, :, start:stop]
            )
        if offset <= 0:
            return
        # A graph on the ``_capture_offset`` grid holds at least ``offset``
        # cache frames; the rest are masked out and keep the finite values the
        # zero-initialized storage last held, like padded rows do.
        static_att_rows = statics.att_cache.unflatten(3, (2, graph_batch))[..., :offset, :]
        if att_rows is None:
            assert att_cache is not None
            _copy_attention_cache(
                static_att_rows[:, :, :, :, :rows],
                att_cache.unflatten(3, (2, batch_size))[:, :, :, :, start:stop],
                max_copy_bytes=att_copy_max_bytes,
            )
        else:
            for row, source in enumerate(att_rows[start:stop]):
                row_offset = int(source.shape[-2])
                target = static_att_rows[:, :, :, :, row, :, :row_offset]
                if isinstance(source, SegmentedAttCache):
                    source.copy_to(target)
                    continue
                spans = source.spans() if isinstance(source, (StreamingAttCache, PromptBackedAttCache)) else (source,)
                position = 0
                for span in spans:
                    stop_frame = position + int(span.shape[-2])
                    _copy_attention_cache(
                        target[..., position:stop_frame, :],
                        span,
                        max_copy_bytes=att_copy_max_bytes,
                    )
                    position = stop_frame

    def _group_fills(self, groups: list[tuple[int, int]], after=None, **inputs) -> list[Callable]:
        """Per replay group, a ``fill(statics)`` that copies the group's requests in, then runs ``after``."""
        fills = []
        start = 0
        for graph_batch, rows in groups:

            def fill(statics, *, _graph_batch=graph_batch, _start=start, _stop=start + rows):
                self._fill_static_inputs(
                    statics,
                    graph_batch=_graph_batch,
                    start=_start,
                    stop=_stop,
                    att_copy_max_bytes=self.att_copy_max_bytes,
                    **inputs,
                )
                if after is not None:
                    after(statics, _graph_batch, _start, _stop)

            fills.append(fill)
            start += rows
        return fills

    def _statics(
        self,
        arena: WholeEulerExecutionArena,
        *,
        graph_batch: int,
        channels: int,
        query_cap: int,
        spk_dim: int,
        att_cache: torch.Tensor,
        key_frames: int,
        **slots: torch.Tensor,
    ) -> _WholeEulerStatics:
        with torch.inference_mode(False), torch.no_grad():
            return _WholeEulerStatics(
                x=arena.get_x_staging(graph_batch, channels, query_cap, dtype=self._euler_dtype),
                mu_cfg=arena.get_mu_staging(graph_batch, channels, query_cap),
                speakers_cfg=arena.get_speakers_staging(graph_batch, spk_dim),
                cond_cfg=arena.get_cond_staging(graph_batch, channels, query_cap),
                cnn_cache=arena.get_cnn_cache_in(graph_batch),
                att_cache=att_cache,
                attn_mask=arena.get_mask_staging(graph_batch, query_cap, key_frames),
                time_embeddings=arena.get_time_embeddings(graph_batch),
                lengths=arena.get_lengths_staging(graph_batch) if self.ragged_body is not None else None,
                modulation=arena.get_modulation(self.modulation_fn) if self.modulation_fn is not None else None,
                **slots,
            )

    def _capture(
        self,
        key: tuple,
        *,
        graph_batch: int,
        channels: int,
        query_cap: int,
        spk_dim: int,
        offset: int,
        fill,
    ) -> tuple | None:
        arena = self.arena
        # Reserve the steady offset plus two query buckets, and the largest
        # graph batch, up front, so every offset on the way there
        # (304 -> 368 -> 400) and every batch size share one storage. Two
        # buckets because a final chunk carries the lookahead tail past one
        # (50 + 6 mel frames). The wide offset-0 prompt solve fits within that;
        # adding its width on top of the steady offset would hold ~300 frames
        # per row that nothing uses.
        capacity = max(offset + query_cap, max(offset, self._att_capacity) + 2 * self.query_bucket_frames)
        rows = self.micro_batch_size
        if self.att_slots:
            # Streaming chunks run from the slot pool; the arena only holds
            # what reaches it (the prompt solve or fallback), not a steady batch.
            capacity, rows = offset + query_cap, graph_batch
        capacity = _align_up(capacity, _ATT_FRAME_ALIGN)
        if self._cache and not arena.att_cache_fits(max(graph_batch, rows), offset + query_cap):
            # The captured graphs hold views of the current storage: retire
            # them, or they keep it alive beside the larger replacement.
            self._flush()
            reserve = _align_up(offset + 2 * query_cap, _ATT_FRAME_ALIGN)
            if self.device.type == "cuda" and reserve > capacity:
                self._reserved_frames = reserve

        def capture_at(frames: int, *, retry_oom: bool = False) -> tuple | None:
            try:
                statics = self._statics(
                    arena,
                    graph_batch=graph_batch,
                    channels=channels,
                    query_cap=query_cap,
                    spk_dim=spk_dim,
                    att_cache=arena.att_cache_view(graph_batch, offset, start=query_cap, capacity=frames, rows=rows),
                    key_frames=offset + query_cap,
                )
                out_cnn_cache = arena.get_cnn_cache_out(graph_batch)
                out_att_cache = arena.att_cache_view(graph_batch, offset + query_cap, capacity=frames, rows=rows)
                fill(statics)
            except Exception as error:
                if retry_oom and isinstance(error, torch.OutOfMemoryError):
                    raise
                logger.warning("Failed to allocate static buffers for Whole-Euler graph key: %s", key, exc_info=True)
                self._unsupported.add(key)
                return None
            storage = arena._att
            return self._record(
                key,
                statics,
                out_cnn_cache,
                out_att_cache,
                graph_batch=graph_batch,
                where=f"att storage rows/frames={int(storage.shape[3]) // 2}/{int(storage.shape[5])}",
                retry_pre_capture_oom=retry_oom,
            )

        if self._reserved_frames > capacity:
            try:
                return capture_at(self._reserved_frames, retry_oom=True)
            except torch.OutOfMemoryError:
                pass
            self._flush()
        return capture_at(capacity)

    def _record(
        self,
        key: tuple,
        statics: _WholeEulerStatics,
        out_cnn_cache: torch.Tensor,
        out_att_cache: torch.Tensor,
        *,
        graph_batch: int,
        where: str,
        retry_pre_capture_oom: bool = False,
        query_invariant_mask: bool = False,
    ) -> tuple | None:
        """Return a captured graph or decline replay so the caller can fall back."""
        static_x = statics.x
        loop_args = (statics, out_cnn_cache, out_att_cache)
        memory_before = _memory_snapshot(self.device)
        warmup_started = time.perf_counter()
        try:
            initial_x = static_x.clone()
        except torch.OutOfMemoryError:
            if retry_pre_capture_oom:
                raise
            if self.device.type == "cuda":
                self._disable("input clone ran out of memory", key)
            else:
                logger.warning("Skipping Whole-Euler graph %s after input clone OOM", key)
            return None
        capture_entered = False
        try:
            current_stream = _graph_api(self.device).current_stream(self.device)
            warmup_stream = _graph_api(self.device).Stream(device=self.device)
            warmup_stream.wait_stream(current_stream)
            try:
                with (
                    _graph_api(self.device).stream(warmup_stream),
                    torch.no_grad(),
                    _graph_execution_context(self.device),
                ):
                    for _ in range(3):
                        static_x.copy_(initial_x)
                        self._run_euler_loop(
                            *loop_args, batch_size=graph_batch, query_invariant_mask=query_invariant_mask
                        )
            finally:
                current_stream.wait_stream(warmup_stream)
            warmup_host_s = time.perf_counter() - warmup_started
            static_x.copy_(initial_x)
            graph = _new_graph(self.device)
            capture_entered = True
            capture_started = time.perf_counter()
            capture_kwargs = (
                {"stream": self._capture_stream, "pool": self._capture_pool}
                if self._capture_stream is not None
                else {"pool": current_platform.get_global_graph_pool()}
            )
            with (
                torch.no_grad(),
                _graph_execution_context(self.device),
                pause_gc_during_capture(),
                _graph_api(self.device).graph(graph, **capture_kwargs),
            ):
                static_final_x = self._run_euler_loop(
                    *loop_args, batch_size=graph_batch, query_invariant_mask=query_invariant_mask
                )
            capture_host_s = time.perf_counter() - capture_started
        except Exception as error:
            if retry_pre_capture_oom and not capture_entered and isinstance(error, torch.OutOfMemoryError):
                raise
            _raise_npu_capture_failure(self)
            self._disable("capture failed", key)
            return None

        self._stats["captures"] += 1
        self._record_peak()
        logger.info(
            "Captured Whole-Euler CFM device graph for shape %s "
            "(cache=%d/%d, %s, stats=%s, warmup_host_s=%.3f, capture_host_s=%.3f)%s",
            key,
            len(self._cache) + len(self._slot_graphs) + 1,
            self.max_graphs,
            where,
            self.stats_snapshot(),
            warmup_host_s,
            capture_host_s,
            _format_memory_delta(memory_before, _memory_snapshot(self.device)),
        )
        return (statics, static_final_x, out_cnn_cache, out_att_cache, graph)

    @staticmethod
    def _graph_key(graph_batch, query_cap, offset, x):
        return ("whole_euler", graph_batch, query_cap, offset, str(x.dtype), str(x.device))

    def has_cached_arena_graph(
        self,
        *,
        batch_size: int,
        mel_width: int,
        offset: int,
        x: torch.Tensor,
        att_keep: tuple[int, int] | None = None,
    ) -> bool:
        """Check all uniform-width arena keys without capturing or changing replay statistics."""
        if not 0 < batch_size <= self.max_graph_batch or not self._cache:
            return False
        query_cap = _capture_query_width(mel_width, self.query_widths, self._tail_query_width)
        offset_cap = _capture_offset(offset, self.offset_bucket_frames, sum(att_keep) if att_keep is not None else 0)
        return all(
            self._graph_key(graph_batch, query_cap, offset_cap, x) in self._cache
            for graph_batch, _ in self._plan_groups(batch_size)
        )

    def _ensure_graph(
        self,
        *,
        graph_batch: int,
        query_cap: int,
        offset: int,
        x: torch.Tensor,
        spk_dim: int,
        fill,
    ) -> tuple | None:
        # One graph per (batch, capture query width, cache offset).
        # Presence of cnn/att/mask is data copied into static buffers, not a key.
        key = self._graph_key(graph_batch, query_cap, offset, x)
        if key in self._unsupported:
            return None
        if key in self._cache:
            self._stats["hits"] += 1
            return key
        if self._companions and self.stats_snapshot()["cache_size"] >= self.max_graphs:
            self._release_companions()
        if len(self._cache) + len(self._slot_graphs) >= self.max_graphs:
            self._unsupported.add(key)
            return None
        entry = self._capture(
            key,
            graph_batch=graph_batch,
            channels=int(x.shape[1]),
            query_cap=query_cap,
            spk_dim=spk_dim,
            offset=offset,
            fill=fill,
        )
        if entry is None:
            return None
        self._cache[key] = entry
        return key

    def _release_companions(self) -> None:
        for peer in self._companions:
            peer._flush()
        self._companions.clear()

    def _new_companion(self):
        peer = WholeEulerCFMGraphWrapper(
            self.estimator,
            n_timesteps=self.n_timesteps,
            inference_cfg_rate=self.inference_cfg_rate,
            att_cache_dtype=self.att_cache_dtype,
            max_graphs=1,
            micro_batch_size=self.micro_batch_size,
            query_bucket_frames=self.query_widths,
            ragged_body=self.ragged_body,
            modulation_fn=self.modulation_fn,
            max_companions=0,
        )
        peer._capture_stream = torch.cuda.Stream(device=self.device)
        peer._capture_pool = torch.cuda.graph_pool_handle()
        return peer

    def _parallel_entry(self, groups, fills, *, x, query_cap, offset, spk_dim, group_caps=None):
        if (
            len(groups) < 2
            or self._max_companions == 0
            or x.dtype != torch.float16
            or self.device.type != "cuda"
            or torch.version.hip is not None
            or self.att_slots
            or self.ragged_body is None
            or not offset
        ):
            return []
        main = torch.cuda.current_stream(self.device)
        available = []
        unused = list(self._companions)
        for lane in range(min(len(groups) - 1, self._max_companions)):
            if groups[lane + 1][0] != self.micro_batch_size:
                break
            width = query_cap if group_caps is None else group_caps[lane + 1]
            key = self._graph_key(self.micro_batch_size, width, offset, x)
            peer = next((worker for worker in unused if key in worker._cache), None)
            if peer is not None:
                unused.remove(peer)
                available.append((peer._capture_stream, peer._cache[key]))
                continue
            if len(self._companions) >= self._max_companions or self.stats_snapshot()["cache_size"] >= self.max_graphs:
                break
            if self.query_widths and offset < self._att_capacity and any(key in w._cache for w in self._companions):
                break
            peer = None
            try:
                peer = self._new_companion()
                peer._att_capacity = self._att_capacity
                stream = peer._capture_stream
                stream.wait_stream(main)
                try:
                    with torch.cuda.stream(stream):
                        captured = peer._ensure_graph(
                            graph_batch=self.micro_batch_size,
                            query_cap=width,
                            offset=offset,
                            x=x,
                            spk_dim=spk_dim,
                            fill=fills[lane + 1],
                        )
                finally:
                    main.wait_stream(stream)
                if captured is None:
                    peer._flush()
                    self._max_companions = len(self._companions)
                    break
                self._companions.append(peer)
                available.append((stream, peer._cache[key]))
            except torch.OutOfMemoryError:
                if peer is not None:
                    peer._flush()
                torch.accelerator.empty_cache()
                self._max_companions = len(self._companions)
                logger.info("Retaining %d secondary CFM workspaces after insufficient memory", self._max_companions)
                break
        return available

    def _run_groups(self, groups, fills, entries, parallel):
        main = torch.cuda.current_stream(self.device) if parallel else None
        i = 0
        try:
            while i < len(groups):
                active = []
                for j, (stream, entry) in enumerate(parallel or (), 1):
                    if i + j >= len(groups) or groups[i + j][0] != self.micro_batch_size:
                        break
                    stream.wait_stream(main)
                    with torch.cuda.stream(stream):
                        fills[i + j](entry[0])
                        entry[4].replay()
                    active.append((stream, entry))
                if len(active) > self._stats.get("peak_secondary_streams", 0):
                    self._stats["peak_secondary_streams"] = len(active)
                    logger.info("MiniCPM-o replayed %d independent CFM micro-batches concurrently", 1 + len(active))
                entry = entries[i]
                fills[i](entry[0])
                entry[4].replay()
                yield groups[i], entry
                i += 1
                for stream, entry in active:
                    main.wait_stream(stream)
                    yield groups[i], entry
                    i += 1
        finally:
            for stream, _ in parallel or ():
                main.wait_stream(stream)

    def _run_capture_widths(self, groups, fills, entries, caps, *, x, query_cap, offset, spk_dim):
        args = dict(x=x, query_cap=query_cap, offset=offset, spk_dim=spk_dim)
        if offset and self._max_companions and groups[-1][0] < self.micro_batch_size:
            neighbors = (len(groups) - 1) % (self._max_companions + 1)
            if neighbors and all(size == self.micro_batch_size for size, _ in groups[-neighbors - 1 : -1]):
                cut = len(groups) - neighbors - 1
                if cut:
                    yield from self._run_capture_widths(groups[:cut], fills[:cut], entries[:cut], caps[:cut], **args)
                groups, fills, entries, caps = (items[cut:] for items in (groups, fills, entries, caps))
                order = [len(groups) - 1, *range(neighbors)]
                wave, copies, graphs, widths = ([items[i] for i in order] for items in (groups, fills, entries, caps))
                peers = self._parallel_entry(wave, copies, group_caps=widths, **args)
                if peers and len(peers) == neighbors:
                    results = list(self._run_groups(wave, copies, graphs, peers))
                    yield from results[1:]
                    yield results[0]
                    return
        if len(set(caps)) == 1:
            args["query_cap"] = caps[0]
            parallel = self._parallel_entry(groups, fills, **args)
            yield from self._run_groups(groups, fills, entries, parallel)
            return
        start = 0
        while start < len(groups):
            stop = start + self._max_companions + 1
            parallel = self._parallel_entry(groups[start:stop], fills[start:stop], **args, group_caps=caps[start:stop])
            stop = start + 1 + len(parallel or ())
            yield from self._run_groups(groups[start:stop], fills[start:stop], entries[start:stop], parallel)
            start = stop

    def _group_entries(
        self,
        cache: dict[tuple, tuple],
        ensure: Callable[..., tuple | None],
        groups: list[tuple[int, int]],
        fills: list,
        group_caps=None,
        group_pool_prefixes: list[int] | None = None,
        **entry_args,
    ) -> list[tuple] | None:
        """Acquire every group before replay changes request state in place.

        Hold only keys so a later capture can release the old arena. If it
        retires an earlier group, acquire that group again before replay.
        """
        for _ in range(2):
            keys = []
            for i, ((graph_batch, _), fill) in enumerate(zip(groups, fills, strict=True)):
                if group_caps is not None:
                    entry_args["query_cap"] = group_caps[i]
                if group_pool_prefixes is not None:
                    entry_args["pool_prefix"] = group_pool_prefixes[i]
                key = ensure(graph_batch=graph_batch, fill=fill, **entry_args)
                if key is None:
                    return None
                keys.append(key)
            if all(key in cache for key in keys):
                return [cache[key] for key in keys]
        return None

    def _ensure_slot_pool(self, keep: tuple[int, int]) -> AttSlotPool | None:
        """The slot pool for streaming trim ``keep``: a steady cache plus the widest chunk per slot."""
        if not self.att_slots or not self.enabled:
            return None
        prefix, suffix = int(keep[0]), int(keep[1])
        pool = self.slot_pool
        if pool is None:
            if prefix < 0 or suffix <= 0 or self.query_bucket_frames <= 1:
                return None
            max_query = max(self.query_widths) if self.query_widths else self.query_bucket_frames
            max_query = max(max_query, self.slot_pool_min_query_frames)
            frames = _align_up(prefix + suffix + max_query, _ATT_FRAME_ALIGN)
            try:
                pool = AttSlotPool(
                    self.arena,
                    slots=self.att_slots,
                    frames=frames,
                    suffix=suffix,
                    att_copy_max_bytes=self.att_copy_max_bytes,
                )
            except torch.OutOfMemoryError:
                logger.warning("Whole-Euler slot pool (%d x %d frames) does not fit", self.att_slots, frames)
                self.att_slots = 0
                return None
            self.slot_pool = pool
            gib = pool.bytes() / 2**30
            logger.info("Whole-Euler slot pool: %d x %d frames, %.2f GiB", pool.slots, pool.frames, gib)
        return pool if pool.suffix == suffix else None

    @staticmethod
    def _slot_graph_key(
        graph_batch: int,
        query_cap: int,
        prefix: int,
        full_rows: int,
        qi: bool,
    ) -> tuple:
        if prefix == full_rows and not qi:
            return ("whole_euler_slots", graph_batch, query_cap)
        return ("whole_euler_slots", graph_batch, query_cap, prefix, qi)

    def _ensure_slot_graph(
        self,
        *,
        graph_batch: int,
        query_cap: int,
        channels: int,
        spk_dim: int,
        fill,
        pool_prefix: int | None = None,
        query_invariant_mask: bool = False,
    ) -> tuple | None:
        """Return the slot graph key, capturing on first use."""
        pool = self.slot_pool
        assert pool is not None
        full_rows = 2 * pool.slots
        prefix = full_rows if pool_prefix is None else min(full_rows, max(2 * graph_batch, int(pool_prefix)))
        qi = bool(query_invariant_mask)
        key = self._slot_graph_key(graph_batch, query_cap, prefix, full_rows, qi)
        if key in self._slot_graphs:
            self._stats["hits"] += 1
            return key
        if key in self._unsupported:
            return None
        if len(self._cache) + len(self._slot_graphs) >= self.max_graphs:
            self._unsupported.add(key)
            return None
        arena = self._slot_arena
        att_view = pool.rows() if prefix == full_rows else pool.rows()[:, :, :, :prefix]
        try:
            with torch.inference_mode(False), torch.no_grad():
                statics = self._statics(
                    arena,
                    graph_batch=graph_batch,
                    channels=channels,
                    query_cap=query_cap,
                    spk_dim=spk_dim,
                    att_cache=att_view,
                    key_frames=pool.frames,
                    slot_rows=arena._buffer("slot_rows", (2 * graph_batch,), dtype=torch.long),
                    # Nothing is written until a replay says where.
                    slot_positions=arena._buffer(
                        "slot_positions", (2 * graph_batch, query_cap), new=_minus_ones, dtype=torch.int32
                    ),
                )
                out_cnn_cache = arena.get_cnn_cache_out(graph_batch)
                fill(statics)
        except Exception:
            logger.warning("Failed to allocate static buffers for Whole-Euler graph key: %s", key, exc_info=True)
            self._unsupported.add(key)
            return None
        where = f"slot pool {prefix // 2}/{pool.slots} x {pool.frames} frames"
        entry = self._record(
            key,
            statics,
            out_cnn_cache,
            att_view,
            graph_batch=graph_batch,
            where=where,
            query_invariant_mask=qi,
        )
        if entry is None:
            return None
        self._slot_graphs[key] = entry
        return key

    def _replay_slots(
        self,
        *,
        x_cap: torch.Tensor,
        mu_cap: torch.Tensor,
        cond_cap: torch.Tensor,
        speakers_cfg: torch.Tensor,
        cnn_cache: torch.Tensor | None,
        att_rows: list,
        attn_mask: torch.Tensor | None,
        mel_width: int,
        query_cap: int,
        row_lengths: list[int],
        lengths: torch.Tensor | int,
        att_keep: tuple[int, int],
        groups: list[tuple[int, int]],
        query_invariant_mask: bool = False,
        discard_att_rows: list[bool] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[ResidentAttCache | torch.Tensor]] | None:
        """``replay`` on resident caches (``AttSlotPool``); ``None`` leaves the batch to the arena.

        Each row's new frames take free frames of its slot, its logical
        ``[current | cache]`` mask is scattered onto the slot, the graph writes
        and attends in place, and the trim drops frames from the row's layout.
        With ``row_offsets`` the cache columns span the longest row's cache.
        """
        pool = self._ensure_slot_pool(att_keep)
        if pool is None:
            return None
        if attn_mask is None and any(length != mel_width for length in row_lengths):
            # Without a mask the arena path lets every row attend all current
            # frames, a row's padding included; a slot never holds padding.
            return None
        batch_size = len(att_rows)
        offsets = [int(row.shape[5]) for row in att_rows]
        # Everything that can refuse the pool is checked before a slot changes.
        if min(offsets) < pool.suffix or any(
            offset + length > pool.frames for offset, length in zip(offsets, row_lengths, strict=True)
        ):
            return None
        seen: set[int] = set()
        adopt = []
        for row in att_rows:
            resident = isinstance(row, ResidentAttCache) and row.pool is pool and id(row) not in seen
            if resident:
                seen.add(id(row))
            elif row.dtype != pool.dtype:
                return None
            adopt.append(not resident)
        if sum(adopt) > pool.free_slots:
            return None
        handles: list[ResidentAttCache] = []
        for row, needs in zip(att_rows, adopt, strict=True):
            handle = pool.adopt(row.materialize() if isinstance(row, ResidentAttCache) else row) if needs else row
            assert handle is not None
            handles.append(handle)

        # Per CFG row, in one host buffer (one copy to the device): its pool
        # row, the slot frame each query writes (-1: none), and the slot frame
        # of each logical key (a row's current padding maps past the slot and
        # is dropped). On CUDA write directly into the pre-allocated pinned
        # staging slice to avoid a per-step 268 KB mmap() + double copy.
        rows_cfg, keys = 2 * batch_size, mel_width + max(offsets)
        cols = 1 + query_cap + keys
        host_shape = (rows_cfg, cols)
        new_frames: list[np.ndarray] = []
        free = getattr(pool, "_free_mask_scratch", None)
        if free is None or free.shape != (pool.frames,):
            free = np.ones(pool.frames, dtype=bool)
            free[: pool.suffix] = False
            pool._free_mask_scratch = free
        suffix_np = getattr(pool, "_suffix_range_np", None)
        if suffix_np is None or len(suffix_np) != pool.suffix:
            suffix_np = np.arange(pool.suffix, dtype=np.int64)
            pool._suffix_range_np = suffix_np
        suffix_len = int(pool.suffix)
        q_end = 1 + query_cap
        k_cached_start = q_end + mel_width

        def _fill_slot_host(host: np.ndarray) -> None:
            host[:, :q_end] = -1
            host[:, q_end:] = pool.frames
            for row, (handle, length) in enumerate(zip(handles, row_lengths, strict=True)):
                layout = handle.layout
                if layout:
                    free[layout] = False
                frames = np.flatnonzero(free)[:length]
                if layout:
                    free[layout] = True
                new_frames.append(frames)
                slot2 = 2 * handle.slot
                host[row, 0] = slot2
                host[row + batch_size, 0] = slot2 + 1
                host[row, 1 : 1 + length] = frames
                host[row, q_end : q_end + length] = frames
                n_layout = len(layout)
                if n_layout:
                    host[row, k_cached_start : k_cached_start + n_layout] = layout
                if suffix_len:
                    host[row, k_cached_start + n_layout : k_cached_start + n_layout + suffix_len] = suffix_np
            # Unconditional half shares identical query/key positions (cols 1:).
            host[batch_size:, 1:] = host[:batch_size, 1:]

        device = x_cap.device
        if device.type == "cuda" and torch.version.hip is None:
            ring = self._slot_index_host_ring
            n_ring = len(ring)
            start_idx = self._slot_index_host_cursor
            needed = rows_cfg * cols
            max_query = max(self.query_widths) if self.query_widths else max(query_cap, self.slot_pool_min_query_frames)
            min_elements = max(needed, 2 * max(32, pool.slots) * (1 + max_query + pool.frames))
            chosen_idx = -1
            # Prefer an already-allocated free slot large enough to avoid live cudaHostAlloc.
            for off in range(n_ring):
                cand_idx = (start_idx + off) % n_ring
                buf = ring[cand_idx]
                hbuf = buf._host
                done = buf._done
                if (
                    hbuf is not None
                    and hbuf.dtype == torch.int64
                    and hbuf.numel() >= needed
                    and (done is None or done.query())
                ):
                    chosen_idx = cand_idx
                    break
            if chosen_idx < 0:
                chosen_idx = start_idx
                for off in range(n_ring):
                    cand_idx = (start_idx + off) % n_ring
                    done = ring[cand_idx]._done
                    if done is None or done.query():
                        chosen_idx = cand_idx
                        break
            host_buf = ring[chosen_idx]
            self._slot_index_host_cursor = (chosen_idx + 1) % n_ring
            with host_buf.stage(host_shape, torch.int64, device, min_elements=min_elements) as staged:
                _fill_slot_host(staged.numpy())
                index = torch.empty(host_shape, dtype=torch.int64, device=device)
                index.copy_(staged, non_blocking=True)
        else:
            host = np.empty(host_shape, dtype=np.int64)
            _fill_slot_host(host)
            index = to_device_nonblocking(torch.from_numpy(host), device)
        slot_rows, positions, columns = index.split((1, query_cap, keys), dim=1)
        if attn_mask is None:
            fused_mask = _build_slot_mask_fused(
                columns,
                None,
                None,
                rows_cfg=rows_cfg,
                mel_width=mel_width,
                query_cap=query_cap,
                keys=keys,
                pool_frames=pool.frames,
            )
            if fused_mask is not None:
                slot_mask = fused_mask
            else:
                key_mask = torch.zeros((rows_cfg, 1, pool.frames + 1), dtype=torch.bool, device=device)
                key_mask.scatter_(2, columns.unsqueeze(1), True)
                # Uniform rows (all row_lengths == mel_width > 0): valid and padded
                # queries attend the exact same key set, so an expanded zero-copy
                # view matches _pad_invalid_queries bit-for-bit with 5 fewer ops.
                slot_mask = key_mask[:, :, : pool.frames].expand(rows_cfg, query_cap, pool.frames)
        else:
            if isinstance(lengths, torch.Tensor):
                cfg_lengths = lengths
            elif (
                device.type == "cuda"
                and torch.version.hip is None
                and (stager := getattr(self, "_slot_lengths_stager", None)) is not None
            ):
                cfg_lengths = stager(row_lengths * 2, device)
            else:
                cfg_lengths = index_to_device(row_lengths * 2, device)
            fused_mask = _build_slot_mask_fused(
                columns,
                attn_mask,
                cfg_lengths,
                rows_cfg=rows_cfg,
                mel_width=mel_width,
                query_cap=query_cap,
                keys=keys,
                pool_frames=pool.frames,
            )
            if fused_mask is not None:
                slot_mask = fused_mask
            else:
                columns_exp = columns.unsqueeze(1).expand(-1, mel_width, -1)
                slot_mask = torch.zeros((rows_cfg, query_cap, pool.frames + 1), dtype=torch.bool, device=device)
                slot_mask[:, :mel_width].scatter_(2, columns_exp, attn_mask[:, :mel_width, :keys])
                slot_mask = _pad_invalid_queries(slot_mask[..., : pool.frames], cfg_lengths)
        request_rows = slot_rows.squeeze(1).unflatten(0, (2, batch_size))
        request_positions = positions.unflatten(0, (2, batch_size))

        def copy_slots(statics: _WholeEulerStatics, graph_batch: int, start: int, stop: int) -> None:
            count = stop - start
            static_rows = statics.slot_rows.unflatten(0, (2, graph_batch))
            static_positions = statics.slot_positions.unflatten(0, (2, graph_batch))
            static_rows[:, :count].copy_(request_rows[:, start:stop])
            static_positions[:, :count].copy_(request_positions[:, start:stop])
            if count < graph_batch:
                # Padded rows only read (the first row's slot) and never write.
                static_rows[:, count:].copy_(request_rows[:, start : start + 1].expand(-1, graph_batch - count))
                static_positions[:, count:].fill_(-1)

        fills = self._group_fills(
            groups,
            copy_slots,
            x=x_cap,
            mu_cfg=mu_cap,
            speakers_cfg=speakers_cfg,
            cond_cfg=cond_cap,
            attn_mask=slot_mask,
            cnn_cache=cnn_cache,
            att_cache=None,
            att_rows=None,
            offset=0,
            lengths=lengths,
        )
        full_rows = 2 * pool.slots
        use_compact = self.device.type == "cuda" and torch.version.hip is None and self.dtype == torch.float32
        group_pool_prefixes: list[int] = []
        g_start = 0
        for graph_batch, rows in groups:
            g_stop = g_start + rows
            max_slot = max(h.slot for h in handles[g_start:g_stop])
            prefix = (
                2 * graph_batch
                if use_compact and graph_batch >= 8 and max_slot < graph_batch and 2 * graph_batch < full_rows
                else full_rows
            )
            group_pool_prefixes.append(prefix)
            g_start = g_stop
        qi = bool(
            query_invariant_mask or (self.device.type == "cuda" and torch.version.hip is None and attn_mask is None)
        )
        entries = self._group_entries(
            self._slot_graphs,
            self._ensure_slot_graph,
            groups,
            fills,
            group_pool_prefixes=group_pool_prefixes,
            query_cap=query_cap,
            channels=int(x_cap.shape[1]),
            spk_dim=int(speakers_cfg.shape[1]),
            query_invariant_mask=qi,
        )
        if entries is None:
            return None

        chunk_mel = x_cap.new_empty((batch_size, int(x_cap.shape[1]), mel_width))
        out_cnn = torch.empty(self._slot_arena._cnn_cache_shape(batch_size), device=device, dtype=self.dtype)
        out_cnn_rows = out_cnn.unflatten(2, (2, batch_size))
        start = 0
        for (graph_batch, rows), fill, entry in zip(groups, fills, entries, strict=True):
            stop = start + rows
            statics, static_final_x, out_cnn_cache, _, graph = entry
            fill(statics)
            graph.replay()
            chunk_mel[start:stop].copy_(static_final_x[:rows, :, :mel_width])
            out_cnn_rows[:, :, :, start:stop].copy_(out_cnn_cache.unflatten(2, (2, graph_batch))[:, :, :, :rows])
            start = stop

        out_handles: list[ResidentAttCache | torch.Tensor] = []
        for idx, (handle, frames) in enumerate(zip(handles, new_frames, strict=True)):
            if discard_att_rows is not None and discard_att_rows[idx]:
                # Writing only into free slot frames leaves pool.suffix and
                # handle.layout untouched; return the caller's original cache
                # unchanged and let any newly adopted temporary slot recycle.
                out_handles.append(att_rows[idx])
                continue
            layout = [*frames.tolist(), *handle.layout]
            # The streaming frames the trim keeps are its first range.
            _, kept = _att_keep_ranges(len(layout) + pool.suffix, att_keep)[0]
            handle.layout = layout[:kept]
            out_handles.append(handle)
        self._stats["slot_replays"] += 1
        return chunk_mel, out_cnn, out_handles

    def _prewarm_slot_host_buffers(self, pool: AttSlotPool) -> None:
        """Pre-allocate pinned host staging rings so live slot replays never call cudaHostAlloc."""
        if self.device.type != "cuda" or torch.version.hip is not None:
            return
        max_query = max(self.query_widths) if self.query_widths else max(self.slot_pool_min_query_frames, 64)
        min_elements = 2 * max(32, pool.slots) * (1 + max_query + pool.frames)
        for buf in self._slot_index_host_ring:
            with buf.stage((1,), torch.int64, self.device, min_elements=min_elements):
                pass
        stager = getattr(self, "_slot_lengths_stager", None)
        if stager is not None:
            for _ in range(stager._slots):
                stager([0], self.device)
        # Pre-warm fused Triton slot-mask kernels (uniform + ragged) so the
        # first live Whole-Euler replay incurs zero Triton JIT/cache-load spike.
        try:
            dummy_cols = torch.zeros((2, 4), dtype=torch.int64, device=self.device)
            dummy_mask = torch.ones((2, 2, 4), dtype=torch.bool, device=self.device)
            dummy_lens = torch.full((2,), 2, dtype=torch.int64, device=self.device)
            _build_slot_mask_fused(
                dummy_cols,
                None,
                None,
                rows_cfg=2,
                mel_width=2,
                query_cap=2,
                keys=4,
                pool_frames=pool.frames,
            )
            _build_slot_mask_fused(
                dummy_cols,
                dummy_mask,
                dummy_lens,
                rows_cfg=2,
                mel_width=2,
                query_cap=2,
                keys=4,
                pool_frames=pool.frames,
            )
        except Exception:
            pass

    def _precapture_slots(self, *, channels: int, spk_dim: int) -> int:
        """Capture every slot-pool graph (batch grid x capture widths); the cache offset is not a key."""
        pool = self.slot_pool
        assert pool is not None
        full_rows = 2 * pool.slots
        before = self._stats["captures"]
        shape = {"channels": channels, "spk_dim": spk_dim, "fill": self._precapture_fill}
        use_compact = self.device.type == "cuda" and torch.version.hip is None and self.dtype == torch.float32
        keys: list[tuple[int, int, int, bool]] = []
        for graph_batch, query_cap in itertools.product(sorted(self._graph_batches(), reverse=True), self.query_widths):
            if use_compact and graph_batch >= 8 and 2 * graph_batch < full_rows:
                keys.append((graph_batch, query_cap, 2 * graph_batch, True))
            keys.append((graph_batch, query_cap, full_rows, True))
        room = self.max_graphs - (len(self._cache) + len(self._slot_graphs))
        if len(keys) > room:
            logger.warning(
                "Whole-Euler slot precapture requested %d graphs; max_graphs budget is %d (room=%d). "
                "Excess shapes will execute eagerly",
                len(keys),
                self.max_graphs,
                room,
            )
            keys = keys[: max(0, room)]
        for graph_batch, query_cap, prefix, qi in keys:
            if (
                self._ensure_slot_graph(
                    graph_batch=graph_batch,
                    query_cap=query_cap,
                    pool_prefix=prefix,
                    query_invariant_mask=qi,
                    **shape,
                )
                is None
            ):
                break
        self._prewarm_slot_host_buffers(pool)
        return self._stats["captures"] - before

    def precapture_full_pool_fallbacks(self) -> int:
        """Capture full-pool fallback twins for already-captured compact prefix slot graphs."""
        pool = self.slot_pool
        if not self.enabled or pool is None or not self._slot_graphs:
            return 0
        full_rows = 2 * pool.slots
        before = self._stats["captures"]
        for key, entry in list(self._slot_graphs.items()):
            if len(key) < 5 or key[0] != "whole_euler_slots":
                continue
            _, graph_batch, query_cap, prefix, qi = key
            if prefix >= full_rows:
                continue
            full_key = self._slot_graph_key(graph_batch, query_cap, full_rows, full_rows, qi)
            if full_key in self._slot_graphs or full_key in self._unsupported:
                continue
            statics = entry[0]
            self._ensure_slot_graph(
                graph_batch=graph_batch,
                query_cap=query_cap,
                channels=int(statics.x.shape[1]),
                spk_dim=int(statics.speakers_cfg.shape[1]),
                fill=self._precapture_fill,
                pool_prefix=full_rows,
                query_invariant_mask=qi,
            )
        return self._stats["captures"] - before

    @staticmethod
    def _precapture_fill(statics: _WholeEulerStatics) -> None:
        # The zero-initialized staging buffers are finite; a ragged body also
        # needs lengths within its query width for the causal cache gather.
        if statics.attn_mask is not None and statics.attn_mask.dtype == torch.bool:
            statics.attn_mask.fill_(True)
        if statics.lengths is not None:
            statics.lengths.fill_(int(statics.x.shape[2]))
        if statics.slot_rows is not None:
            rows = int(statics.slot_rows.numel())
            pool_rows = int(statics.att_cache.shape[3]) if isinstance(statics.att_cache, torch.Tensor) else 0
            if pool_rows >= rows:
                statics.slot_rows.copy_(
                    torch.arange(rows, device=statics.slot_rows.device, dtype=statics.slot_rows.dtype)
                )
        if statics.slot_positions is not None:
            statics.slot_positions.fill_(-1)

    def precapture(
        self,
        *,
        offsets: Iterable[int],
        steady: int,
        channels: int,
        spk_dim: int,
        max_graph_bytes: int = 1 << 30,
        setup_batch_limit: int = 1,
        keep: tuple[int, int] | None = None,
        tail_frames: int = 0,
    ) -> int:
        """Capture Whole-Euler graphs for one prompt before serving. Returns the capture count."""
        if not self.enabled:
            return 0
        if self.att_slots and keep is not None and self._ensure_slot_pool(keep) is not None:
            return self._precapture_slots(channels=int(channels), spk_dim=int(spk_dim))
        self._att_capacity = max(self._att_capacity, int(steady))
        grid = sorted({_capture_offset(int(o), self.offset_bucket_frames, int(steady)) for o in offsets}, reverse=True)
        widths = self.query_widths
        if not widths:
            return 0
        keys = [(b, w, o) for b in sorted(self._graph_batches(), reverse=True) for w in widths for o in grid]
        if tail_frames > 0:
            if (
                self.device.type == "cuda"
                and torch.version.hip is None
                and len(widths) == 1
                and tail_frames < widths[0]
            ):
                self._tail_query_width = widths[0] + tail_frames
            tail_widths = sorted(
                {_capture_query_width(w + tail_frames, widths, self._tail_query_width) for w in widths} - set(widths)
            )
            keys.extend(
                (b, w, o) for b in sorted(self._graph_batches(), reverse=True) for w in tail_widths for o in grid
            )
        if setup_batch_limit > 1 and keep is not None:
            prompt_width = _capture_query_width(keep[0], widths, self._tail_query_width)
            for batch in self._graph_batches():
                key = (batch, prompt_width, 0)
                if 1 < batch <= setup_batch_limit and key not in keys:
                    keys.append(key)
        room = self.max_graphs - (len(self._cache) + len(self._slot_graphs))
        if len(keys) > room:
            logger.warning(
                "Whole-Euler precapture requested %d graphs; max_graphs budget is %d (room=%d). "
                "Excess shapes will execute eagerly",
                len(keys),
                self.max_graphs,
                room,
            )
            keys = keys[: max(0, room)]
        x = torch.empty((1, int(channels), 1), device=self.device, dtype=self._euler_dtype)
        ensure = functools.partial(self._ensure_graph, x=x, spk_dim=int(spk_dim), fill=self._precapture_fill)
        before = self._stats["captures"]
        for graph_batch, query_cap, offset in keys:
            memory_before, arena_before = _memory_snapshot(self.device), self.arena.att_bytes()
            if ensure(graph_batch=graph_batch, query_cap=query_cap, offset=offset) is None:
                break
            memory_after = _memory_snapshot(self.device)
            if memory_before is not None and memory_after is not None:
                # What the graph itself holds, apart from the shared arena.
                held = memory_after[1] - memory_before[1] - (self.arena.att_bytes() - arena_before)
                if held > max_graph_bytes:
                    # A capture failure disables every graph (see _capture): stop before one runs the device dry.
                    logger.warning(
                        "Whole-Euler precapture stopped at %s: one graph reserved %.2f GiB; the rest capture lazily",
                        (graph_batch, query_cap, offset),
                        held / 2**30,
                    )
                    break
        return self._stats["captures"] - before

    def replay(
        self,
        *,
        x: torch.Tensor,
        mu_cfg: torch.Tensor,
        speakers_cfg: torch.Tensor,
        cond_cfg: torch.Tensor,
        cnn_cache: torch.Tensor | None,
        att_cache: torch.Tensor | list[torch.Tensor] | None,
        attn_mask: torch.Tensor | None = None,
        mel_frames: int | None = None,
        pad_frames: int = 0,
        valid_lengths: list[int] | None = None,
        att_keep: tuple[int, int] | None = None,
        prompt_lengths: list[int] | None = None,
        discard_att_rows: list[bool] | None = None,
        discard_history: list[bool] | None = None,
        prompt_rows: bool = False,
        trim_masked_queries: bool = False,
        query_invariant_mask: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | list[torch.Tensor]] | None:
        """Solve the chunk through captured graphs; ``None`` sends it to the step/eager path.

        ``att_cache`` is the stacked ``(n_t, depth, 2, 2B, heads, L, head_dim)``
        split K/V estimator cache, or one ``(n_t, depth, 2, B, heads, L, head_dim)``
        tensor per request. The result has the same form, or exact-size immutable rows
        for prompt setup, trimmed by ``att_keep`` (``_att_keep_ranges``) on the way out. Per request,
        caches move straight into and out of the arena and no stacked copy of
        the batch's cache is ever built. ``sum(att_keep)`` is also the steady
        cache length the arena reserves.

        Request caches are updated in place: holding the old and new cache of
        every request at once was the largest block of Stage-2 memory at high
        concurrency (~7 GiB at 16 requests). A new one is allocated with room
        for the steady length ``sum(att_keep)`` and returned as a view of its
        first frames, so it also grows in place (``_resized_frame_view``). The
        caller hands over those caches; a tensor shared by several rows (the
        prompt state) is never written.

        ``valid_lengths`` (one per request; needs ``ragged_body``) solves rows
        of different lengths in one graph, as ``_decode_cfm`` does eagerly:
        ``mu_cfg`` is padded to the longest row and ``attn_mask`` masks each
        row's padding. The new cache then always comes back per request, each
        row keeping only its own current frames.

        ``prompt_lengths`` overrides the prefix in ``att_keep`` per request.
        Arena rows are written directly at their final retained length, so a
        shorter prompt does not require a second allocation to trim its cache.
        With `discard_att_rows`, marked arena rows return their input cache
        unchanged as a placeholder. The caller discards those terminal states.
        """
        _check_graph_failure(self)
        self._stats["calls"] += 1

        if (
            not self.enabled
            or x.device.type not in {"cuda", "npu"}
            or _graph_api(self.device).is_current_stream_capturing()
        ):
            return None

        batch_size = int(x.shape[0])
        if batch_size > self.max_graph_batch:
            return None
        groups = self._plan_groups(batch_size)
        row_keeps = [att_keep] * batch_size
        if prompt_lengths is not None:
            if att_keep is None or len(prompt_lengths) != batch_size:
                return None
            row_keeps = [(length, att_keep[1]) for length in prompt_lengths]
            att_keep = (max(prompt_lengths), att_keep[1])

        att_rows = None if att_cache is None or isinstance(att_cache, torch.Tensor) else list(att_cache)
        # Mixed histories use per-row masks and output slices in either the
        # resident slot pool or the padded arena.
        mixed_offsets = att_rows is not None and len({int(row.shape[5]) for row in att_rows}) != 1
        if (
            mixed_offsets
            and x.device.type != "cuda"
            and not self.row_offsets
            and not (x.device.type == "npu" and self.npu_mixed_history)
        ):
            return None
        if att_rows is not None:
            if len(att_rows) != batch_size or (mixed_offsets and (valid_lengths is None or attn_mask is None)):
                return None
            row_offsets = [int(row.shape[5]) for row in att_rows]
            offset = max(row_offsets)
        else:
            offset = int(att_cache.shape[5]) if att_cache is not None else 0
            row_offsets = [offset] * batch_size
        mel_width = int(mu_cfg.shape[2])
        att_rows_out = prompt_rows or att_rows is not None or valid_lengths is not None or prompt_lengths is not None
        if valid_lengths is not None:
            if self.ragged_body is None or len(valid_lengths) != batch_size:
                return None
            pad_frames = 0
            mel_frames = mel_width
        elif mel_frames is None:
            mel_frames = mel_width - pad_frames
        if att_keep is not None:
            self._att_capacity = max(self._att_capacity, sum(att_keep))

        query_cap = _capture_query_width(mel_width, self.query_widths, self._tail_query_width)
        x_cap, mu_cap, cond_cap = _pad_query_for_capture(x, mu_cfg, cond_cfg, query_cap)
        row_lengths = [mel_width] * batch_size if valid_lengths is None else [int(n) for n in valid_lengths]
        lengths: torch.Tensor | int | None = None
        if self.ragged_body is not None:
            lengths = mel_width
            if valid_lengths is not None:
                if (
                    x.device.type == "cuda"
                    and torch.version.hip is None
                    and (stager := getattr(self, "_slot_lengths_stager", None)) is not None
                ):
                    lengths = stager((*row_lengths, *row_lengths), x.device)
                else:
                    lengths = index_to_device((*row_lengths, *row_lengths), x.device)
        if (
            self.att_slots
            and att_rows is not None
            and pad_frames == 0
            and att_keep is not None
            and (not mixed_offsets or self.row_offsets)
        ):
            slotted = self._replay_slots(
                x_cap=x_cap,
                mu_cap=mu_cap,
                cond_cap=cond_cap,
                speakers_cfg=speakers_cfg,
                cnn_cache=cnn_cache,
                att_rows=att_rows,
                attn_mask=attn_mask,
                mel_width=mel_width,
                query_cap=query_cap,
                row_lengths=row_lengths,
                lengths=lengths,
                att_keep=att_keep,
                groups=groups,
                query_invariant_mask=query_invariant_mask,
                discard_att_rows=discard_att_rows,
            )
            if slotted is not None:
                if prompt_lengths is not None:
                    for idx, (cache, length) in enumerate(zip(slotted[2], prompt_lengths, strict=True)):
                        if isinstance(cache, ResidentAttCache) and not (
                            discard_att_rows is not None and discard_att_rows[idx]
                        ):
                            cache.layout = cache.layout[:length]
                return slotted
            if not self.enabled:
                return None
        # NPU mixed-offset arena replay is controlled by the NPU batching configuration.
        if mixed_offsets and x.device.type != "cuda" and not (x.device.type == "npu" and self.npu_mixed_history):
            return None
        stream_history = x.is_cuda and not self.att_slots and discard_history is not None and pad_frames == 0
        if att_rows is not None:
            att_rows = _materialize_att_rows(att_rows, keep_streaming=stream_history, keep_segmented=True)
        segment_att_rows = (
            valid_lengths is not None and x.device.type == "npu" and self.segmented_att_copy_max_bytes > 0
        )
        offset_cap = _capture_offset(offset, self.offset_bucket_frames, sum(att_keep) if att_keep is not None else 0)
        mask_cap = _build_capture_mask(
            attn_mask=attn_mask,
            batch_size=batch_size,
            query_cap=query_cap,
            offset=offset,
            mel_width=mel_width,
            mel_frames=mel_frames,
            device=x.device,
            offset_cap=offset_cap,
            key_masks=self._capture_key_masks,
        )
        if isinstance(lengths, torch.Tensor):
            # Queries past a row's length take its first query's mask, as
            # capture padding does.
            mask_cap = _pad_invalid_queries(mask_cap, lengths)
        group_caps = [query_cap] * len(groups)
        row_caps = [query_cap] * batch_size
        if trim_masked_queries and stream_history and valid_lengths is not None and len(groups) > 1:
            start = 0
            for index, (_, rows) in enumerate(groups):
                stop = start + rows
                cap = _capture_query_width(max(row_lengths[start:stop]), self.query_widths, self._tail_query_width)
                if 0 < cap < query_cap:
                    group_caps[index] = cap
                    row_caps[start:stop] = [cap] * rows
                start = stop
        segments_by_shape = {
            (length, row_offset, keep, cap): _whole_euler_att_segments(
                mel_width=length, query_cap=cap, offset=row_offset, keep=keep
            )
            for length, row_offset, keep, cap in set(zip(row_lengths, row_offsets, row_keeps, row_caps, strict=True))
        }
        segments = segments_by_shape[row_lengths[0], row_offsets[0], row_keeps[0], row_caps[0]]
        keep_len = sum(length for _, length in segments)

        arena = self.arena
        chunk_mel = x.new_empty((batch_size, int(x.shape[1]), mel_frames))
        out_cnn = torch.empty(
            (self.n_timesteps, arena.depth, 2 * batch_size, arena.cnn_channels, arena.cnn_width),
            device=x.device,
            dtype=self.dtype,
        )
        out_cnn_rows = out_cnn.unflatten(2, (2, batch_size))
        out_att: torch.Tensor | None = None
        out_att_rows = None
        request_att: list[torch.Tensor | SegmentedAttCache] = []
        if not att_rows_out:
            out_att = torch.empty(
                (self.n_timesteps, arena.depth, 2, 2 * batch_size, arena.heads, keep_len, arena.head_dim),
                device=x.device,
                dtype=self.att_cache_dtype,
            )
            out_att_rows = out_att.unflatten(3, (2, batch_size))
        # A ragged body writes each row's exact CNN cache; only the bucket
        # padding (``pad_frames``) is then cleared. Otherwise every padded position is.
        cnn_pad = pad_frames if self.ragged_body is not None else query_cap - mel_frames

        def fills_for_width(width):
            mask = (
                mask_cap
                if width == query_cap
                else torch.cat((mask_cap[:, :width, :width], mask_cap[:, :width, query_cap:]), dim=-1)
            )
            return self._group_fills(
                groups,
                x=x_cap[..., :width],
                mu_cfg=mu_cap[..., :width],
                speakers_cfg=speakers_cfg,
                cond_cfg=None if cond_cap is None else cond_cap[..., :width],
                attn_mask=mask,
                cnn_cache=cnn_cache,
                att_cache=att_cache if att_rows is None else None,
                att_rows=att_rows,
                offset=offset,
                lengths=lengths,
            )

        by_width = {width: fills_for_width(width) for width in set(group_caps)}
        fills = by_width[group_caps[0]] if len(by_width) == 1 else [by_width[w][i] for i, w in enumerate(group_caps)]
        entries = self._group_entries(
            self._cache,
            self._ensure_graph,
            groups,
            fills,
            group_caps=group_caps,
            query_cap=query_cap,
            offset=offset_cap,
            x=x,
            spk_dim=int(speakers_cfg.shape[1]),
        )
        if entries is None:
            return None
        owners = Counter(row.data_ptr() for row in (att_rows or ()) if hasattr(row, "data_ptr"))

        start = 0
        for (graph_batch, rows), entry in self._run_capture_widths(
            groups,
            fills,
            entries,
            group_caps,
            x=x,
            query_cap=query_cap,
            offset=offset_cap,
            spk_dim=int(speakers_cfg.shape[1]),
        ):
            stop = start + rows
            _, static_final_x, out_cnn_cache, out_att_cache, _ = entry

            cap = row_caps[start]
            emitted_width = min(cap, mel_frames)
            chunk_mel[start:stop, :, :emitted_width].copy_(static_final_x[:rows, :, :emitted_width])
            if emitted_width < mel_frames:
                chunk_mel[start:stop, :, emitted_width:].zero_()
            if cnn_pad > 0:
                # (n_timesteps, depth, ...): put the block axis first for the helper.
                _zero_padded_cnn_cache(out_cnn_cache.transpose(0, 1), self.estimator, cnn_pad)
            out_cnn_rows[:, :, :, start:stop].copy_(out_cnn_cache.unflatten(2, (2, graph_batch))[:, :, :, :rows])
            att_src = out_att_cache.unflatten(3, (2, graph_batch))[:, :, :, :, :rows]
            if pad_frames > 0:
                # The static output is scratch until the next replay, so the
                # padded frames are cleared once here rather than per copy.
                att_src[..., mel_frames:mel_width, :] = 0.0
            if out_att_rows is not None:
                _copy_frame_segments(
                    out_att_rows[:, :, :, :, start:stop], att_src, segments, max_copy_bytes=self.att_copy_max_bytes
                )
            else:
                for row in range(rows):
                    discard = (discard_att_rows is not None and discard_att_rows[start + row]) or (
                        discard_history is not None and discard_history[start + row]
                    )
                    if discard:
                        if isinstance(att_cache, list):
                            request_att.append(att_cache[start + row])
                            continue
                        if att_rows is not None:
                            request_att.append(att_rows[start + row])
                            continue
                    keep = row_keeps[start + row]
                    old = att_rows[start + row] if att_rows is not None else None
                    if (
                        stream_history
                        and old is not None
                        and old.dtype == self.att_cache_dtype
                        and keep is not None
                        and keep[0] > 0
                    ):
                        if keep[1] <= int(old.shape[-2]) <= sum(keep):
                            width = row_lengths[start + row]
                            current = att_src[:, :, :, :, row, :, :width, :]
                            if not isinstance(old, StreamingAttCache) and int(old.shape[-2]) + width <= sum(keep):
                                request_att.append(PromptBackedAttCache.prepend(old, current))
                                continue
                            if isinstance(old, PromptBackedAttCache):
                                row_segments = segments_by_shape[width, row_offsets[start + row], keep, cap]
                                request_att.append(
                                    StreamingAttCache.from_trimmed_graph(att_src[:, :, :, :, row], keep, row_segments)
                                )
                                continue
                            if isinstance(old, StreamingAttCache):
                                if (old.capacity, old.suffix) != keep or owners[old.data_ptr()] != 1:
                                    old = old.materialize()
                            ring = old if isinstance(old, StreamingAttCache) else StreamingAttCache(old, keep)
                            ring.prepend(current)
                            request_att.append(ring)
                            continue
                    if isinstance(old, (StreamingAttCache, PromptBackedAttCache)):
                        old = old.materialize()
                    row_segments = segments_by_shape[row_lengths[start + row], row_offsets[start + row], keep, cap]
                    shape = (
                        self.n_timesteps,
                        arena.depth,
                        2,
                        2,
                        arena.heads,
                        sum(length for _, length in row_segments),
                        arena.head_dim,
                    )
                    # The row's old cache was copied into the arena by ``fill``.
                    if isinstance(old, SegmentedAttCache) or (
                        segment_att_rows
                        and keep is not None
                        and old is not None
                        and old.shape[5] == keep[0]
                        and old.dtype == self.att_cache_dtype
                        and _resized_frame_view(old, keep[0]) is not None
                        and _resized_frame_view(old, keep[0] + 1) is None
                    ):
                        if "segmented_att_rows" not in self._stats:
                            logger.info(
                                "Whole-Euler segmented cache first hit: %s old frames, %s new frames",
                                old.shape[5],
                                row_lengths[start + row],
                            )
                        request_att.append(
                            SegmentedAttCache.from_replay(
                                old,
                                att_src[:, :, :, :, row],
                                row_segments,
                                row_lengths[start + row],
                                query_cap,
                                max_copy_bytes=self.segmented_att_copy_max_bytes,
                            )
                        )
                        self._stats["segmented_att_rows"] = self._stats.get("segmented_att_rows", 0) + 1
                        continue
                    request = None
                    if old is not None and old.dtype == self.att_cache_dtype and owners[old.data_ptr()] == 1:
                        request = _resized_frame_view(old, shape[5])
                    reused = request is not None
                    if request is None:
                        # Room for the steady length, so the cache grows into it in place.
                        room = shape[5] if prompt_rows else max(shape[5], sum(keep) if keep is not None else 0)
                        request = torch.empty(
                            (*shape[:5], room, shape[6]), device=x.device, dtype=self.att_cache_dtype
                        )[..., : shape[5], :]
                    _copy_frame_segments(
                        request,
                        att_src[:, :, :, :, row],
                        row_segments,
                        max_copy_bytes=self.att_copy_max_bytes,
                        old_history_start=cap if reused and x.is_cuda else None,
                    )
                    request_att.append(request)
            start = stop

        return chunk_mel, out_cnn, (request_att if att_rows_out else out_att)

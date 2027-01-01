# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/codec_triton/stream.py @ d3612b0.
# The codec implements the VibeVoice acoustic tokenizer architecture (Copyright (c) 2025 Microsoft, MIT License).
# ruff: noqa: N803
"""Frame-by-frame VibeVoice codec on Triton kernels, one CUDA graph replay per frame.

``TritonCodecStream`` mirrors ``vllm_omni.model_executor.models.haru.vibevoice_codec.CodecStream``. Each
direction keeps its streaming state in static tensors and captures the
fixed-shape one-frame step for the stream's batch size in CUDA graphs, so a
live frame costs one input copy, one graph replay and one output copy.

State layout (private to this backend): one tensor ``[B, context, C_in]`` per
layer holding the last ``context`` input frames of its convolution (kernel -
stride frames for a conv, 6 for a block's depthwise conv, 1 for a transposed
conv). The state is double-buffered: a step reads one buffer set and writes
the other, and one graph is captured per direction of that swap.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from weakref import WeakKeyDictionary

import torch
from torch import nn
from vllm.triton_utils import tl, triton

from vllm_omni.model_executor.models.haru.codec_triton import kernels
from vllm_omni.model_executor.models.haru.configuration_haru import DEFAULT_GRAPH_BUCKETS
from vllm_omni.model_executor.models.haru.pdl import is_pdl_supported
from vllm_omni.model_executor.models.haru.vibevoice_codec import (
    Block,
    CausalConv1d,
    CausalConvTranspose1d,
    VibeVoiceCodec,
)

Layer = tuple[Callable, kernels.Params, tuple[int, int]]  # kernel function, parameters, state shape [context, C_in]


def _layers(modules: list[nn.Module]) -> list[Layer]:
    """Kernel layers of an encoder or decoder ``sequence()``."""
    layers: list[Layer] = []
    for m in modules:
        if isinstance(m, Block):
            layers.append((kernels.block, kernels.block_params(m), (m.conv.context, m.conv.in_channels)))
        elif isinstance(m, CausalConv1d):
            layers.append((kernels.conv, kernels.conv_params(m), (m.context, m.in_channels)))
        elif isinstance(m, CausalConvTranspose1d):
            layers.append((kernels.conv_transpose, kernels.conv_transpose_params(m), (1, m.weight.shape[0])))
        else:
            raise TypeError(f"unknown codec layer {type(m).__name__}")
    return layers


def _run(
    layers: list[Layer], x: torch.Tensor, state: list[torch.Tensor], new_state: list[torch.Tensor]
) -> torch.Tensor:
    """Run ``layers`` on x ``[B, T, C]``, reading ``state`` and writing every tensor of ``new_state``."""
    normed = None  # first RMSNorm of the next block, when the previous kernel already produced it
    for i, (function, params, _) in enumerate(layers):
        following = layers[i + 1] if i + 1 < len(layers) else None
        next_block = following[1] if following is not None and following[0] is kernels.block else None
        next_norm = None if next_block is None else next_block["norm_w"]
        if function is kernels.block:
            x, normed = function(params, x, state[i], new_state[i], normed, next_norm)
        else:
            eps = 0.0 if next_block is None else next_block["eps"]
            x, normed = function(params, x, state[i], new_state[i], next_norm, eps)
    return x


class _FrameGraph:
    """The one-frame step of one codec direction for a fixed batch, as CUDA graphs over static buffers."""

    def __init__(
        self,
        layers: list[Layer],
        batch: int,
        in_shape: tuple[int, int],
        out_shape: tuple[int, ...],
        device: torch.device,
        pool: tuple[int, int],
    ):
        self.layers, self.batch, self.out_shape, self.pool = layers, batch, out_shape, pool
        self.input = torch.zeros(batch, *in_shape, device=device, dtype=torch.bfloat16)
        self.states = [
            [torch.zeros(batch, *shape, device=device, dtype=torch.bfloat16) for *_, shape in layers] for _ in range(2)
        ]
        self.current = 0  # index of the buffer set holding the live state
        self.graphs: list[torch.cuda.CUDAGraph] = []
        self.outputs: list[torch.Tensor] = []

    @torch.no_grad()
    def build(self) -> None:
        """Compile the kernels with one eager step, then capture a graph per state-swap direction."""
        if self.graphs:
            return
        spare = 1 - self.current
        _run(self.layers, self.input, self.states[self.current], self.states[spare])  # only overwrites `spare`
        graphs, outputs = [], []
        for source in (0, 1):
            graph = torch.cuda.CUDAGraph()
            # thread_local: other threads of the process may use CUDA during the capture
            with torch.cuda.graph(graph, pool=self.pool, capture_error_mode="thread_local"):
                outputs.append(_run(self.layers, self.input, self.states[source], self.states[1 - source]))
            graphs.append(graph)
        self.graphs, self.outputs = graphs, outputs

    def step(self, frame: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Advance every row by one frame; returns a fresh tensor of ``out_shape`` in ``dtype``."""
        self.input.copy_(frame.reshape(self.input.shape))
        self.graphs[self.current].replay()
        output = self.outputs[self.current]
        self.current = 1 - self.current
        return output.view(self.out_shape).to(dtype, copy=True)

    def reset(self, rows: torch.Tensor | list[int] | None) -> None:
        for state in self.states[self.current]:
            if rows is None:
                state.zero_()
            else:
                state[rows] = 0


_LAYERS: WeakKeyDictionary[VibeVoiceCodec, tuple[list[Layer], list[Layer]]] = WeakKeyDictionary()


def _codec_layers(codec: VibeVoiceCodec) -> tuple[list[Layer], list[Layer]]:
    """Encoder and decoder kernel layers of ``codec``, built once and shared by all its streams."""
    if codec not in _LAYERS:
        _LAYERS[codec] = (_layers(codec.encoder.sequence()), _layers(codec.decoder.sequence()))
    return _LAYERS[codec]


@triton.jit
def _packed_state_gather_kernel(
    pool_slab_ptr,
    buf_flat_ptr,
    slot_ids_ptr,
    layer_offsets_ptr,
    layer_sizes_ptr,
    total_elems,
    batch,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Gather all codec layer states for ``batch`` slots into contiguous per-layer buffers in 1 kernel."""
    layer_idx = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    off = tl.load(layer_offsets_ptr + layer_idx).to(tl.int64)
    sz = tl.load(layer_sizes_ptr + layer_idx).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    slot = tl.load(slot_ids_ptr + row).to(tl.int64)
    if slot >= 0:
        src_base = slot * total_elems + off
        dst_base = off * batch + row * sz
        for i in range(0, sz, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            mask = offs < sz
            val = tl.load(pool_slab_ptr + src_base + offs, mask=mask)
            tl.store(buf_flat_ptr + dst_base + offs, val, mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _packed_state_scatter_kernel(
    buf_flat_ptr,
    pool_slab_ptr,
    slot_ids_ptr,
    layer_offsets_ptr,
    layer_sizes_ptr,
    total_elems,
    batch,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Scatter updated per-layer codec states back into ``pool_slab[slot_ids[row]]`` in 1 kernel."""
    layer_idx = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    slot = tl.load(slot_ids_ptr + row).to(tl.int64)
    off = tl.load(layer_offsets_ptr + layer_idx).to(tl.int64)
    sz = tl.load(layer_sizes_ptr + layer_idx).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if slot >= 0:
        src_base = off * batch + row * sz
        dst_base = slot * total_elems + off
        for i in range(0, sz, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            mask = offs < sz
            val = tl.load(buf_flat_ptr + src_base + offs, mask=mask)
            tl.store(pool_slab_ptr + dst_base + offs, val, mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


class _PoolGraph:
    """One-frame step of one codec direction for a padded bucket ``batch``, with packed 1-kernel state gather/scatter.

    Every active conversation owns a stable slot index in a single contiguous ``pool_slab [total_slots, total_elems]``.
    Each replay launches ONE fused Triton gather kernel into shared contiguous per-layer scratch buffers, runs all
    Triton codec layers, and launches ONE fused Triton scatter kernel back to ``pool_slab`` — all inside one CUDA graph
    (collapsing 68 index_select + 68 index_copy_ calls per step down to 4 kernels total).
    """

    def __init__(
        self,
        layers: list[Layer],
        pool_slab: torch.Tensor,
        shared_buf_in_flat: torch.Tensor,
        shared_buf_out_flat: torch.Tensor,
        layer_offsets: list[int],
        layer_sizes: list[int],
        layer_offsets_gpu: torch.Tensor,
        layer_sizes_gpu: torch.Tensor,
        total_elems: int,
        max_slots: int,
        batch: int,
        in_shape: tuple[int, int],
        out_shape: tuple[int, ...],
        device: torch.device,
        pool: tuple[int, int],
    ):
        self.layers = layers
        self.pool_slab = pool_slab
        self.buf_in_flat = shared_buf_in_flat
        self.buf_out_flat = shared_buf_out_flat
        self.layer_offsets_gpu = layer_offsets_gpu
        self.layer_sizes_gpu = layer_sizes_gpu
        self.total_elems = total_elems
        self.num_layers = len(layers)
        self.max_slots = max_slots
        self.batch = batch
        self.out_shape = out_shape
        self.pool = pool
        self.input = torch.zeros(batch, *in_shape, device=device, dtype=torch.bfloat16)
        self.dummy_slots = torch.full((batch,), -1, device=device, dtype=torch.long)
        self.slot_ids = self.dummy_slots.clone()
        # Contiguous [batch, context, C_in] views carved out of the shared 128B-aligned flat scratch slab.
        self.buf_in = [
            shared_buf_in_flat[off * batch : off * batch + sz * batch].view(batch, *shape)
            for (_, _, shape), off, sz in zip(layers, layer_offsets, layer_sizes, strict=True)
        ]
        self.buf_out = [
            shared_buf_out_flat[off * batch : off * batch + sz * batch].view(batch, *shape)
            for (_, _, shape), off, sz in zip(layers, layer_offsets, layer_sizes, strict=True)
        ]
        self.graph: torch.cuda.CUDAGraph | None = None
        self.output: torch.Tensor | None = None

    def _run_step_ops(self) -> torch.Tensor:
        grid = (self.num_layers, self.batch)
        use_pdl = is_pdl_supported()
        launch_kw = {"launch_pdl": True} if use_pdl else {}
        _packed_state_gather_kernel[grid](
            self.pool_slab,
            self.buf_in_flat,
            self.slot_ids,
            self.layer_offsets_gpu,
            self.layer_sizes_gpu,
            self.total_elems,
            self.batch,
            BLOCK=512,
            USE_PDL=use_pdl,
            num_warps=4,
            **launch_kw,
        )
        out = _run(self.layers, self.input, self.buf_in, self.buf_out)
        _packed_state_scatter_kernel[grid](
            self.buf_out_flat,
            self.pool_slab,
            self.slot_ids,
            self.layer_offsets_gpu,
            self.layer_sizes_gpu,
            self.total_elems,
            self.batch,
            BLOCK=512,
            USE_PDL=use_pdl,
            num_warps=4,
            **launch_kw,
        )
        return out

    @torch.no_grad()
    def build(self) -> None:
        if self.graph is not None:
            return
        # Eager warmup settles Triton compilation and launch_deepest num_stages before capture.
        self._run_step_ops()
        # Collect any unreferenced CUDAGraphs before capture so __del__ cannot fire mid-capture.
        gc.collect()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, capture_error_mode="thread_local"):
            out = self._run_step_ops()
        self.graph = graph
        self.output = out

    def step(self, frames: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        """Advance ``count = frames.shape[0]`` active conversations in one CUDA graph replay."""
        count = int(frames.shape[0])
        self.input[:count].copy_(frames.reshape(count, *self.input.shape[1:]))
        self.slot_ids[:count].copy_(slot_ids)
        if count < self.batch:
            self.slot_ids[count:].copy_(self.dummy_slots[count:])
        assert self.graph is not None and self.output is not None
        self.graph.replay()
        # Clone static CUDA graph output buffer so the next replay cannot overwrite caller state.
        return self.output.view(self.out_shape)[:count].clone()


def _pack_layout(
    layers: list[Layer], device: torch.device
) -> tuple[list[int], list[int], torch.Tensor, torch.Tensor, int]:
    offsets: list[int] = []
    sizes: list[int] = []
    cur = 0
    for _, _, (ctx, c_in) in layers:
        sz = int(ctx) * int(c_in)
        offsets.append(cur)
        sizes.append(sz)
        # Pad each layer's base offset to 64 bf16 elements (128 bytes) for optimal coalescing & Triton alignment.
        cur += ((sz + 63) // 64) * 64
    return (
        offsets,
        sizes,
        torch.tensor(offsets, device=device, dtype=torch.int64),
        torch.tensor(sizes, device=device, dtype=torch.int64),
        cur,
    )


class TritonCodecPool:
    """Slot-indexed batched streaming VibeVoice codec over pre-captured CUDA graph buckets.

    Replaces O(concurrency) sequential ``batch=1`` codec replays with ONE batched CUDA graph
    replay per engine step across any arbitrary active subset of conversations, with zero
    lazy graph captures when new sessions join and 1-kernel packed state gather/scatter.
    """

    def __init__(
        self,
        codec: VibeVoiceCodec,
        max_slots: int,
        max_batch_size: int | None = None,
        buckets: tuple[int, ...] = DEFAULT_GRAPH_BUCKETS,
    ):
        if codec.device.type != "cuda":
            raise ValueError("TritonCodecPool needs the codec on a CUDA device")
        self.codec = codec
        self.max_slots = max(1, int(max_slots))
        self.max_batch_size = (
            min(self.max_slots, max(1, int(max_batch_size)))
            if max_batch_size is not None
            else min(self.max_slots, buckets[-1])
        )
        self.frame_samples = codec.config.frame_samples
        self.latent_dim = codec.config.latent_dim
        self._buckets = sorted({b for b in buckets if b <= self.max_batch_size} | {self.max_batch_size})
        max_bucket = self._buckets[-1]
        encoder, decoder = _codec_layers(codec)

        enc_off, enc_sz, enc_off_g, enc_sz_g, enc_total = _pack_layout(encoder, codec.device)
        dec_off, dec_sz, dec_off_g, dec_sz_g, dec_total = _pack_layout(decoder, codec.device)
        self._enc_slab = torch.zeros(self.max_slots, enc_total, device=codec.device, dtype=torch.bfloat16)
        self._dec_slab = torch.zeros(self.max_slots, dec_total, device=codec.device, dtype=torch.bfloat16)
        # Share one scratch slab pair across all bucket graphs per direction (buckets never execute concurrently).
        enc_buf_in = torch.zeros(max_bucket * enc_total, device=codec.device, dtype=torch.bfloat16)
        enc_buf_out = torch.zeros(max_bucket * enc_total, device=codec.device, dtype=torch.bfloat16)
        dec_buf_in = torch.zeros(max_bucket * dec_total, device=codec.device, dtype=torch.bfloat16)
        dec_buf_out = torch.zeros(max_bucket * dec_total, device=codec.device, dtype=torch.bfloat16)

        pool = torch.cuda.graph_pool_handle()
        self._enc_graphs = {
            b: _PoolGraph(
                encoder,
                self._enc_slab,
                enc_buf_in,
                enc_buf_out,
                enc_off,
                enc_sz,
                enc_off_g,
                enc_sz_g,
                enc_total,
                self.max_slots,
                b,
                (self.frame_samples, 1),
                (b, 1, self.latent_dim),
                codec.device,
                pool,
            )
            for b in self._buckets
        }
        self._dec_graphs = {
            b: _PoolGraph(
                decoder,
                self._dec_slab,
                dec_buf_in,
                dec_buf_out,
                dec_off,
                dec_sz,
                dec_off_g,
                dec_sz_g,
                dec_total,
                self.max_slots,
                b,
                (1, self.latent_dim),
                (b, self.frame_samples),
                codec.device,
                pool,
            )
            for b in self._buckets
        }

    def warmup(self) -> None:
        """Pre-compile kernels and capture every bucket graph once at startup."""
        for b in self._buckets:
            self._enc_graphs[b].build()
            self._dec_graphs[b].build()

    def reset_slot(self, slot_id: int) -> None:
        self._enc_slab[slot_id].zero_()
        self._dec_slab[slot_id].zero_()

    def _pick_bucket(self, count: int) -> int:
        for b in self._buckets:
            if b >= count:
                return b
        raise ValueError(f"batch count {count} exceeds TritonCodecPool max_batch_size={self._buckets[-1]}")

    def encode_batch(self, audio: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        """``audio [K, 3200]`` on GPU + ``slot_ids [K]`` int64 -> latent means ``[K, 1, D]`` (bfloat16)."""
        count = int(audio.shape[0])
        if count == 0:
            return torch.empty((0, 1, self.latent_dim), device=audio.device, dtype=torch.bfloat16)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("TritonCodecPool cannot run inside another CUDA graph capture")
        max_b = self._buckets[-1]
        if count <= max_b:
            graph = self._enc_graphs[self._pick_bucket(count)]
            graph.build()
            return graph.step(audio, slot_ids)
        chunks = []
        for off in range(0, count, max_b):
            end = min(off + max_b, count)
            graph = self._enc_graphs[self._pick_bucket(end - off)]
            graph.build()
            chunks.append(graph.step(audio[off:end], slot_ids[off:end]))
        return torch.cat(chunks, dim=0)

    def decode_batch(self, latents: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        """``latents [K, 1, D]`` on GPU + ``slot_ids [K]`` int64 -> audio ``[K, 3200]`` (bfloat16)."""
        count = int(latents.shape[0])
        if count == 0:
            return torch.empty((0, self.frame_samples), device=latents.device, dtype=torch.bfloat16)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("TritonCodecPool cannot run inside another CUDA graph capture")
        max_b = self._buckets[-1]
        if count <= max_b:
            graph = self._dec_graphs[self._pick_bucket(count)]
            graph.build()
            return graph.step(latents, slot_ids)
        chunks = []
        for off in range(0, count, max_b):
            end = min(off + max_b, count)
            graph = self._dec_graphs[self._pick_bucket(end - off)]
            graph.build()
            chunks.append(graph.step(latents[off:end], slot_ids[off:end]))
        return torch.cat(chunks, dim=0)


class TritonCodecStream:
    """Frame-by-frame encode and decode for ``batch`` parallel conversations, on Triton kernels.

    Same interface and results (up to bfloat16 rounding) as ``CodecStream``. The backend always
    computes in bfloat16, whatever the codec's dtype, and returns tensors in the codec's dtype.

    The kernel parameters are derived from the codec's weights once per codec and shared by all
    its streams; they are not refreshed if the weights change afterwards.

    The CUDA graphs are built on the first ``encode`` / ``decode`` (or by ``warmup()``). The very
    first build on a machine also compiles the kernels (about 15 s); Triton caches the binaries on
    disk, so later processes take about 1 s for their first stream and tens of milliseconds for
    each further one.

    Threading: a stream may be built in one thread and used from another, but calls on one stream
    must not overlap, and it cannot be called while its thread is capturing another CUDA graph. The
    codec's device must be the calling thread's current CUDA device.
    """

    def __init__(self, codec: VibeVoiceCodec, batch: int = 1):
        if codec.device.type != "cuda":
            raise ValueError("TritonCodecStream needs the codec on a CUDA device")
        self.codec = codec
        self.batch = batch
        self.frame_samples = codec.config.frame_samples
        self.latent_dim = codec.config.latent_dim
        encoder, decoder = _codec_layers(codec)
        pool = torch.cuda.graph_pool_handle()
        self._encoder = _FrameGraph(
            encoder, batch, (self.frame_samples, 1), (batch, 1, self.latent_dim), codec.device, pool
        )
        self._decoder = _FrameGraph(
            decoder, batch, (1, self.latent_dim), (batch, self.frame_samples), codec.device, pool
        )

    def warmup(self) -> None:
        """Compile the kernels and capture both graphs now instead of on the first frame."""
        self._encoder.build()
        self._decoder.build()

    def reset(self, rows: torch.Tensor | list[int] | None = None) -> None:
        """Clear all rows, or only the conversations at ``rows``."""
        self._encoder.reset(rows)
        self._decoder.reset(rows)

    def _stream(self, graph: _FrameGraph, frames: torch.Tensor) -> torch.Tensor:
        """Step ``graph`` over frames ``[B, n, ...]`` and concatenate the outputs along dim 1."""
        if frames.shape[0] != self.batch:
            raise ValueError(f"expected {self.batch} rows, got {frames.shape[0]}")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("TritonCodecStream cannot run inside another CUDA graph capture")
        graph.build()
        outputs = [graph.step(frames[:, i], self.codec.dtype) for i in range(frames.shape[1])]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        """``[B, n * 3200]`` new audio -> latent means ``[B, n, D]``."""
        if audio.shape[-1] == 0 or audio.shape[-1] % self.frame_samples:
            raise ValueError(f"audio length must be a positive multiple of {self.frame_samples} samples")
        return self._stream(self._encoder, audio.reshape(audio.shape[0], -1, self.frame_samples))

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """``[B, n, D]`` new latents -> audio ``[B, n * 3200]``."""
        if latents.shape[1] == 0:
            raise ValueError("latents must hold at least one frame")
        return self._stream(self._decoder, latents)

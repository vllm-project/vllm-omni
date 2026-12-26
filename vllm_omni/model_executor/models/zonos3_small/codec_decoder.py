# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3 ZAC-1 streaming audio codec decoder and Stage-1 model wrapper."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from torch import nn
from torch.nn.attention import sdpa_kernel
from vllm.logger import init_logger

from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.model_executor.models.zonos3_small.audio_tokenizer import (
    CODEC_ATTENTION_BACKENDS,
    CONVNEXT_DEPTH,
    CONVNEXT_HIDDEN_DIMENSION,
    CONVNEXT_KERNEL_SIZE,
    DECODER_FILE,
    EXTERNAL_RESAMPLE_RATIO,
    INTERNAL_RESAMPLE_RATIO,
    INTERNAL_SAMPLES_PER_FRAME,
    LARGE_STAGE,
    SEMANTIC_DIMENSION,
    SMALL_STAGE,
    STAGE_PATCH_SIZE,
    ConvNeXtBlock,
    ProjectedTransformer,
    SemanticResidualQuantizer,
    TransformerStageSpec,
    convnext_stack,
    resolve_codec_directory,
    rotary_tables,
    sinc_resample,
    stream_convnext,
)
from vllm_omni.model_executor.models.zonos3_small.constants import NUM_CODEBOOKS, SAMPLE_RATE_HZ, SAMPLES_PER_FRAME
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

BOUNDARY_HOLDBACK_FRAMES = 1
TO_EXTERNAL_KERNEL_TAPS = 770
ISTFT_HEAD_DEPTH = 8
ISTFT_HEAD_WIDTH = 768
ISTFT_FFT_SIZES = (736, 2208)
ISTFT_HOP_SAMPLES = 184
ISTFT_MIXER_KERNEL_SIZE = 127
MAX_SPECTRAL_MAGNITUDE = 1e2
ISTFT_HEAD_LAYER_NORM_EPSILON = 1e-6
INVERSE_FFT_FRAMES = 1024
HEAD_FRAMES_PER_CODE_FRAME = INTERNAL_SAMPLES_PER_FRAME // ISTFT_HOP_SAMPLES
HEAD_FRAMES_PER_BLOCK = INTERNAL_RESAMPLE_RATIO // ISTFT_HOP_SAMPLES

TAIL_CONTEXT_BLOCKS = math.ceil(
    (
        max(ISTFT_FFT_SIZES) // 2
        + ISTFT_MIXER_KERNEL_SIZE // 2
        + (TO_EXTERNAL_KERNEL_TAPS - INTERNAL_RESAMPLE_RATIO) // 2
    )
    / INTERNAL_RESAMPLE_RATIO
)

DECODER_TRANSFORMER_STAGES: tuple[TransformerStageSpec, ...] = (
    replace(LARGE_STAGE, input_dimension=1024, output_dimension=1280),
    replace(SMALL_STAGE, input_dimension=640, output_dimension=768, context_frames=300),
    replace(SMALL_STAGE, input_dimension=384, output_dimension=768),
    replace(SMALL_STAGE, input_dimension=384, output_dimension=768),
    replace(SMALL_STAGE, input_dimension=384, output_dimension=None),
)

DECODER_GRAPH_FRAME_MULTIPLE = 8
MAX_DECODER_GRAPH_FRAMES = 256
STREAM_GRAPH_CHUNK_SIZES: tuple[int, ...] = (2, 4, 6, 8, 16, 24)
STREAM_GRAPH_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
MAX_STREAM_POOL_SLOTS = 32
_UNSET_SLOT_POS = -1_000_000


def patch_up(hidden_states: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Unfold channels into ``patch_size`` frames: ``(B, C, T) -> (B, C / p, T * p)``."""
    batch, channels, frames = hidden_states.shape
    patched = hidden_states.reshape(batch, channels // patch_size, patch_size, frames)
    return patched.permute(0, 1, 3, 2).reshape(batch, channels // patch_size, frames * patch_size)


def inverse_stft(spectrum: torch.Tensor, fft_size: int, window: torch.Tensor, sample_count: int) -> torch.Tensor:
    """Fixed-batch-size inverse STFT avoiding per-length cuFFT plan compilation stalls."""
    batch_size, bin_count, frame_count = spectrum.shape
    rows = batch_size * frame_count
    padded_rows = -(-rows // INVERSE_FFT_FRAMES) * INVERSE_FFT_FRAMES
    frames = spectrum.new_zeros((padded_rows, bin_count))
    frames[:rows].view(batch_size, frame_count, bin_count).copy_(spectrum.transpose(1, 2))
    signal = torch.empty((padded_rows, fft_size), dtype=window.dtype, device=spectrum.device)
    for start in range(0, padded_rows, INVERSE_FFT_FRAMES):
        torch.fft.irfft(
            frames[start : start + INVERSE_FFT_FRAMES],
            fft_size,
            out=signal[start : start + INVERSE_FFT_FRAMES],
        )
    windowed = signal[:rows].view(batch_size, frame_count, fft_size) * window
    output_size = (1, fft_size + ISTFT_HOP_SAMPLES * (frame_count - 1))
    overlapped = F.fold(
        windowed.transpose(1, 2), output_size, kernel_size=(1, fft_size), stride=(1, ISTFT_HOP_SAMPLES)
    ).view(batch_size, -1)
    envelope = F.fold(
        window.pow(2)[None, :, None].expand(1, fft_size, frame_count),
        output_size,
        kernel_size=(1, fft_size),
        stride=(1, ISTFT_HOP_SAMPLES),
    ).view(1, -1)
    start = fft_size // 2
    return overlapped[:, start : start + sample_count] / envelope[:, start : start + sample_count]


class IstftHead(nn.Module):
    """ConvNeXt trunk, two-resolution log-magnitude and phase iSTFT, FIR branch mixer."""

    def __init__(self, convnext_hidden_channels: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            ConvNeXtBlock(ISTFT_HEAD_WIDTH, convnext_hidden_channels) for _ in range(ISTFT_HEAD_DEPTH)
        )
        self.norm = nn.LayerNorm(ISTFT_HEAD_WIDTH, eps=ISTFT_HEAD_LAYER_NORM_EPSILON)
        self.outs = nn.ModuleList(nn.Linear(ISTFT_HEAD_WIDTH, fft_size + 2) for fft_size in ISTFT_FFT_SIZES)
        self.mixer = nn.Conv1d(
            len(ISTFT_FFT_SIZES),
            1,
            ISTFT_MIXER_KERNEL_SIZE,
            padding=ISTFT_MIXER_KERNEL_SIZE // 2,
            bias=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        first_block = self.blocks[0]
        assert isinstance(first_block, ConvNeXtBlock)
        frame_states = convnext_stack(self.blocks, hidden_states.to(first_block.pwconv1.weight.dtype))
        return self.synthesize(self.spectra(frame_states), frame_states.shape[1] * ISTFT_HOP_SAMPLES)

    def spectra(self, frame_states: torch.Tensor) -> list[torch.Tensor]:
        normalized_states = self.norm(frame_states.float())
        spectra: list[torch.Tensor] = []
        for projection in self.outs:
            log_magnitude, phase = projection(normalized_states).transpose(1, 2).chunk(2, dim=1)
            magnitude = torch.exp(log_magnitude).clamp(max=MAX_SPECTRAL_MAGNITUDE)
            spectra.append(torch.polar(magnitude, phase))
        return spectra

    def synthesize(self, spectra: list[torch.Tensor], sample_count: int) -> torch.Tensor:
        branch_waveforms: list[torch.Tensor] = []
        for fft_size, spectrum in zip(ISTFT_FFT_SIZES, spectra, strict=True):
            window = torch.hann_window(fft_size, periodic=True, device=spectrum.device)
            branch_waveforms.append(inverse_stft(spectrum, fft_size, window, sample_count))
        return self.mixer(torch.stack(branch_waveforms, dim=1))[:, 0]


class _StreamBuffers:
    def __init__(self, decoder: Zonos3CodecDecoder, slots: int, device: torch.device, dtype: torch.dtype) -> None:
        pad = CONVNEXT_KERNEL_SIZE - 1
        self.sem_hist = torch.zeros(CONVNEXT_DEPTH, slots, SEMANTIC_DIMENSION, pad, device=device, dtype=torch.float32)
        self.head_hist = torch.zeros(len(decoder.head.blocks), slots, ISTFT_HEAD_WIDTH, pad, device=device, dtype=dtype)
        self.stage_k: list[torch.Tensor] = []
        self.stage_v: list[torch.Tensor] = []
        self.slot_pos: list[torch.Tensor] = []
        for stage in decoder.transformer_stages:
            spec = stage.spec
            hd = spec.model_dimension // spec.head_count
            shape = (spec.layer_count, slots, spec.head_count, spec.context_frames, hd)
            self.stage_k.append(torch.zeros(shape, device=device, dtype=dtype))
            self.stage_v.append(torch.zeros_like(self.stage_k[-1]))
            self.slot_pos.append(
                torch.full((slots, spec.context_frames), _UNSET_SLOT_POS, device=device, dtype=torch.long)
            )


class _StreamKVPool(_StreamBuffers):
    """Preallocated slot pool for batched ring-buffer streaming ZAC-1 decoding."""

    def __init__(
        self, decoder: Zonos3CodecDecoder, max_slots: int, device: torch.device, compute_dtype: torch.dtype
    ) -> None:
        super().__init__(decoder, max_slots + 1, device, compute_dtype)
        self.max_slots = max_slots
        self.scratch_slot = max_slots
        self.free_slots = list(range(max_slots - 1, -1, -1))

    def acquire(self) -> int | None:
        if not self.free_slots:
            return None
        slot = self.free_slots.pop()
        self.sem_hist[:, slot].zero_()
        self.head_hist[:, slot].zero_()
        for pos in self.slot_pos:
            pos[slot].fill_(_UNSET_SLOT_POS)
        return slot

    def release(self, slot: int) -> None:
        if 0 <= slot < self.max_slots:
            self.free_slots.append(slot)


class Zonos3StreamState:
    """Per-request causal state for streaming ZAC-1 decoding (each frame passes the trunk once)."""

    def __init__(
        self,
        decoder: Zonos3CodecDecoder,
        device: torch.device,
        compute_dtype: torch.dtype,
        *,
        slot_id: int = -1,
    ) -> None:
        self.slot_id = slot_id
        self.local_cache = _StreamBuffers(decoder, 1, device, compute_dtype) if slot_id < 0 else None
        self.spectra: list[torch.Tensor] = []
        self.spectra_first_head_frame = 0
        self.pushed_frames = 0
        self.emitted_samples = 0

    def append_spectra(self, spectra: list[torch.Tensor], frames: int) -> None:
        if self.spectra:
            spectra = [torch.cat((old, cur), dim=-1) for old, cur in zip(self.spectra, spectra, strict=True)]
        self.spectra = spectra
        self.pushed_frames += frames


@dataclass(kw_only=True)
class _CodecGraph:
    graph: torch.cuda.CUDAGraph
    codes: torch.Tensor
    hidden_states: torch.Tensor


@dataclass(kw_only=True)
class _StreamGraph(_CodecGraph):
    slot_ids: torch.Tensor
    lengths: torch.Tensor


def _capture_graph(
    run: Callable[[], torch.Tensor], pool: tuple[int, int] | None = None
) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
    run()
    current_omni_platform.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
        hidden = run()
    return graph, hidden


class Zonos3CodecDecoder(nn.Module):
    """ZAC-1 decoder: ``(B, 10, T)`` codes at 15 fps -> ``(B, samples)`` 44.1 kHz audio."""

    def __init__(self) -> None:
        super().__init__()
        self.quantizer = SemanticResidualQuantizer()
        self.transformer_stages = nn.ModuleList(ProjectedTransformer(spec) for spec in DECODER_TRANSFORMER_STAGES)
        self.head = IstftHead(CONVNEXT_HIDDEN_DIMENSION)
        self.register_buffer(
            "to_external_kernel",
            torch.empty(EXTERNAL_RESAMPLE_RATIO, 1, TO_EXTERNAL_KERNEL_TAPS),
            persistent=True,
        )
        self.headroom_gain: float = 1.0
        self._graphs: dict[tuple[int, int], _CodecGraph] = {}
        self._stream_graphs: dict[tuple[int, int], _StreamGraph] = {}
        self._stream_graph_pool: tuple[int, int] | None = None
        self._stream_pool: _StreamKVPool | None = None
        self._compute_dtype: torch.dtype = torch.float32

    def init_stream_pool(self, max_slots: int = MAX_STREAM_POOL_SLOTS) -> None:
        """Lazily allocate the pooled streaming KV cache on CUDA."""
        device = self.to_external_kernel.device
        if device.type != "cuda" or self._stream_pool is not None:
            return
        clamped = max(1, min(max_slots, MAX_STREAM_POOL_SLOTS))
        self._stream_pool = _StreamKVPool(self, clamped, device, self._compute_dtype)

    @torch.no_grad()
    def warmup_stream_graphs(self, batch_sizes: tuple[int, ...] = (1,)) -> None:
        """Pre-capture CUDA graphs for standard streaming chunk lengths using the scratch slot."""
        device = self.to_external_kernel.device
        if device.type != "cuda":
            return
        if self._stream_pool is None:
            self.init_stream_pool()
        pool = self._stream_pool
        if pool is None:
            return
        for b_size in batch_sizes:
            if b_size > STREAM_GRAPH_BATCH_SIZES[-1]:
                continue
            slots = torch.full((b_size,), pool.scratch_slot, dtype=torch.long, device=device)
            lengths = torch.zeros((b_size,), dtype=torch.long, device=device)
            for t_frames in STREAM_GRAPH_CHUNK_SIZES:
                codes = torch.zeros((b_size, NUM_CODEBOOKS, t_frames), dtype=torch.long, device=device)
                _ = self._run_streaming_trunk_pooled_graphed(codes, slots, lengths)

    def create_stream_state(self) -> Zonos3StreamState:
        """Allocate a streaming state, using a pooled CUDA slot when available."""
        device = self.to_external_kernel.device
        slot_id = -1
        if device.type == "cuda":
            if self._stream_pool is None:
                self.init_stream_pool()
            if self._stream_pool is not None:
                acquired = self._stream_pool.acquire()
                if acquired is not None:
                    slot_id = acquired
        return Zonos3StreamState(self, device, self._compute_dtype, slot_id=slot_id)

    def release_stream_state(self, state: Zonos3StreamState) -> None:
        """Return a streaming state's pooled slot (if any) back to the pool."""
        if state.slot_id >= 0 and self._stream_pool is not None:
            self._stream_pool.release(state.slot_id)
            state.slot_id = -1

    @classmethod
    def from_artifact(cls, codec_dir: str | Path, device: torch.device | str) -> Zonos3CodecDecoder:
        """Load ``codec_decoder.safetensors`` onto ``device`` (BF16 transformer + iSTFT ConvNeXt on CUDA)."""
        codec_dir = Path(codec_dir)
        device = torch.device(device)
        decoder_file = codec_dir / DECODER_FILE
        if not decoder_file.is_file():
            raise FileNotFoundError(f"Expected {decoder_file} in codec directory {codec_dir}")
        state = load_safetensors(str(decoder_file), device=str(device))
        decoder = cls()
        decoder.load_state_dict(state, strict=True, assign=True)
        decoder = decoder.eval().requires_grad_(False)
        compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        decoder._compute_dtype = compute_dtype
        if compute_dtype == torch.bfloat16:
            decoder.transformer_stages.to(dtype=compute_dtype)
            decoder.head.blocks.to(dtype=compute_dtype)
        return decoder

    def _run_trunk(self, codes: torch.Tensor) -> torch.Tensor:
        """Map ``codes (B, 10, T)`` -> 240 Hz ``(B, 768, T * 16)`` trunk states."""
        hidden = self.quantizer.decode(codes).to(self._compute_dtype)
        for idx, stage in enumerate(self.transformer_stages):
            hidden = stage(hidden)
            if idx < len(self.transformer_stages) - 1:
                hidden = patch_up(hidden, STAGE_PATCH_SIZE)
        return hidden

    def _run_trunk_graphed(self, codes: torch.Tensor) -> torch.Tensor:
        batch, _, frames = codes.shape
        if codes.device.type != "cuda" or frames > MAX_DECODER_GRAPH_FRAMES:
            return self._run_trunk(codes)
        bucket = -(-frames // DECODER_GRAPH_FRAME_MULTIPLE) * DECODER_GRAPH_FRAME_MULTIPLE
        key = (batch, bucket)
        entry = self._graphs.get(key)
        if entry is None:
            static_codes = torch.zeros((batch, NUM_CODEBOOKS, bucket), dtype=torch.long, device=codes.device)
            static_codes[:, :, :frames].copy_(codes)
            g, static_out = _capture_graph(lambda: self._run_trunk(static_codes))
            entry = _CodecGraph(graph=g, codes=static_codes, hidden_states=static_out)
            self._graphs[key] = entry
        else:
            entry.codes[:, :, :frames].copy_(codes)
            if bucket > frames:
                entry.codes[:, :, frames:].zero_()
        entry.graph.replay()
        return entry.hidden_states[:, :, : frames * HEAD_FRAMES_PER_CODE_FRAME]

    @torch.no_grad()
    def decode(self, codes: torch.Tensor, *, use_cuda_graph: bool = True) -> torch.Tensor:
        """Decode ``(B, 10, T)`` codes -> ``(B, T * 2940)`` 44.1 kHz FP32 waveform."""
        codes = codes.to(device=self.to_external_kernel.device, dtype=torch.long)
        hidden = self._run_trunk_graphed(codes) if use_cuda_graph else self._run_trunk(codes)
        return self._resample(self.head(hidden))

    def _resample(self, internal: torch.Tensor) -> torch.Tensor:
        external = sinc_resample(
            internal.float(),
            self.to_external_kernel.float(),
            INTERNAL_RESAMPLE_RATIO,
            EXTERNAL_RESAMPLE_RATIO,
        )
        return external if self.headroom_gain == 1.0 else external * self.headroom_gain

    def _run_streaming_trunk(
        self,
        codes: torch.Tensor,
        cache: _StreamBuffers,
        lengths: torch.Tensor | int,
        slot_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.quantizer.decode(codes, cache.sem_hist, slot_ids).to(self._compute_dtype)
        offsets = lengths[:, None] if isinstance(lengths, torch.Tensor) else lengths
        for s_idx, stage in enumerate(self.transformer_stages):
            x = stage.input_proj(hidden.transpose(1, 2))
            spec = stage.spec
            hd = spec.model_dimension // spec.head_count
            ctx = spec.context_frames
            write_pos = offsets * (1 << s_idx) + torch.arange(x.shape[1], device=codes.device)[None, :]
            rot_cos, rot_sin = rotary_tables(write_pos.float(), hd)
            rot_cos = rot_cos.unsqueeze(1)
            rot_sin = rot_sin.unsqueeze(1)
            write_idx = write_pos % ctx

            positions = cache.slot_pos[s_idx]
            cur_pos = positions if slot_ids is None else positions.index_select(0, slot_ids)
            cur_pos.scatter_(1, write_idx, write_pos)
            if slot_ids is not None:
                positions.index_copy_(0, slot_ids, cur_pos)
            q_pos = write_pos[:, :, None]
            k_pos = cur_pos[:, None, :]
            allowed = (k_pos <= q_pos) & (k_pos > q_pos - ctx) & (k_pos >= 0)
            attn_mask = torch.where(allowed, 0.0, float("-inf")).to(self._compute_dtype)[:, None, :, :]

            for l_idx, layer in enumerate(stage.layers):
                q, k, v = layer.rotated_qkv(x, rot_cos, rot_sin)
                k_cache = cache.stage_k[s_idx][l_idx]
                v_cache = cache.stage_v[s_idx][l_idx]
                if slot_ids is None:
                    indices = write_idx[:, None, :, None].expand_as(k)
                    k_cache.scatter_(2, indices, k)
                    v_cache.scatter_(2, indices, v)
                else:
                    k_cache[slot_ids[:, None], :, write_idx] = k.transpose(1, 2)
                    v_cache[slot_ids[:, None], :, write_idx] = v.transpose(1, 2)
                    k_cache = k_cache.index_select(0, slot_ids)
                    v_cache = v_cache.index_select(0, slot_ids)
                with sdpa_kernel(CODEC_ATTENTION_BACKENDS):
                    attn_out = F.scaled_dot_product_attention(q, k_cache, v_cache, attn_mask=attn_mask)
                x = layer.add_attention(x, attn_out.transpose(1, 2).reshape_as(x))
            if stage.output_proj is not None:
                x = stage.output_proj(x)
            hidden = x.transpose(1, 2).contiguous()
            if s_idx < len(self.transformer_stages) - 1:
                hidden = patch_up(hidden, STAGE_PATCH_SIZE)

        return stream_convnext(self.head.blocks, hidden, cache.head_hist, slot_ids)

    def _run_streaming_trunk_pooled_graphed(
        self,
        codes: torch.Tensor,
        slot_ids: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Run pooled streaming trunk via CUDA graph for standard chunk sizes."""
        batch_size, _, t_frames = codes.shape
        device = codes.device
        pool = self._stream_pool
        assert pool is not None
        if (
            device.type != "cuda"
            or t_frames not in STREAM_GRAPH_CHUNK_SIZES
            or batch_size > STREAM_GRAPH_BATCH_SIZES[-1]
        ):
            return self._run_streaming_trunk(codes, pool, lengths, slot_ids)

        b_bucket = next(b for b in STREAM_GRAPH_BATCH_SIZES if b >= batch_size)
        key = (b_bucket, t_frames)
        entry = self._stream_graphs.get(key)
        if entry is None:
            if self._stream_graph_pool is None:
                self._stream_graph_pool = torch.cuda.graph_pool_handle()
            static_codes = torch.zeros((b_bucket, NUM_CODEBOOKS, t_frames), dtype=torch.long, device=device)
            static_slots = torch.full((b_bucket,), pool.scratch_slot, dtype=torch.long, device=device)
            static_lengths = torch.zeros((b_bucket,), dtype=torch.long, device=device)
            g, static_out = _capture_graph(
                lambda: self._run_streaming_trunk(static_codes, pool, static_lengths, static_slots),
                self._stream_graph_pool,
            )
            entry = _StreamGraph(
                graph=g,
                codes=static_codes,
                slot_ids=static_slots,
                lengths=static_lengths,
                hidden_states=static_out,
            )
            self._stream_graphs[key] = entry

        entry.codes[:batch_size].copy_(codes)
        entry.slot_ids[:batch_size].copy_(slot_ids)
        entry.lengths[:batch_size].copy_(lengths)
        if b_bucket > batch_size:
            entry.codes[batch_size:].zero_()
            entry.slot_ids[batch_size:].fill_(pool.scratch_slot)
            entry.lengths[batch_size:].zero_()
        entry.graph.replay()
        return entry.hidden_states[:batch_size]

    def _finalize_emit_batch(
        self,
        pending: list[tuple[int, Zonos3StreamState, int]],
        results: list[torch.Tensor | None],
    ) -> None:
        """Run batched iSTFT synthesis + sinc resampling grouped by ``total_head_frames``."""
        by_len: dict[int, list[tuple[int, Zonos3StreamState, int]]] = {}
        for entry in pending:
            state = entry[1]
            by_len.setdefault(state.spectra[0].shape[-1], []).append(entry)

        for total_head_frames, group in by_len.items():
            if len(group) == 1:
                batch_specs = group[0][1].spectra
            else:
                num_bands = len(group[0][1].spectra)
                batch_specs = [torch.cat([entry[1].spectra[b] for entry in group], dim=0) for b in range(num_bands)]
            internal = self.head.synthesize(batch_specs, total_head_frames * ISTFT_HOP_SAMPLES)
            external = self._resample(internal)

            for local_idx, (orig_idx, state, target_samples) in enumerate(group):
                offset_samples = (state.spectra_first_head_frame // HEAD_FRAMES_PER_BLOCK) * EXTERNAL_RESAMPLE_RATIO
                start_idx = state.emitted_samples - offset_samples
                end_idx = target_samples - offset_samples
                results[orig_idx] = external[local_idx, start_idx:end_idx].contiguous()
                state.emitted_samples = target_samples

                next_block = state.emitted_samples // EXTERNAL_RESAMPLE_RATIO
                keep_from_head = max(0, (next_block - TAIL_CONTEXT_BLOCKS) * HEAD_FRAMES_PER_BLOCK)
                drop = keep_from_head - state.spectra_first_head_frame
                if drop > 0 and drop < total_head_frames:
                    state.spectra = [s[..., drop:].contiguous() for s in state.spectra]
                    state.spectra_first_head_frame = keep_from_head

    @torch.no_grad()
    def decode_streaming_batch(
        self,
        items: list[tuple[Zonos3StreamState, torch.Tensor, bool]],
    ) -> list[torch.Tensor]:
        """Advance a batch of streaming states, grouping pooled requests by chunk length for graphed execution."""
        device = self.to_external_kernel.device
        results: list[torch.Tensor | None] = [None] * len(items)
        pending_emit: list[tuple[int, Zonos3StreamState, int]] = []

        def _queue_emit(orig_idx: int, state: Zonos3StreamState, finished: bool) -> None:
            stable_frames = state.pushed_frames if finished else max(0, state.pushed_frames - BOUNDARY_HOLDBACK_FRAMES)
            target_samples = stable_frames * SAMPLES_PER_FRAME
            if target_samples <= state.emitted_samples or not state.spectra:
                results[orig_idx] = torch.zeros((0,), dtype=torch.float32, device=device)
            else:
                pending_emit.append((orig_idx, state, target_samples))

        pooled_groups: dict[int, list[int]] = {}
        for idx, (state, new_codes, finished) in enumerate(items):
            t_new = int(new_codes.shape[-1])
            if t_new == 0:
                _queue_emit(idx, state, finished)
            elif state.slot_id >= 0 and self._stream_pool is not None:
                pooled_groups.setdefault(t_new, []).append(idx)
            else:
                codes = new_codes.to(device=device, dtype=torch.long)
                assert state.local_cache is not None
                hidden = self._run_streaming_trunk(codes, state.local_cache, state.pushed_frames)
                new_specs = self.head.spectra(hidden.transpose(1, 2).contiguous())
                state.append_spectra(new_specs, t_new)
                _queue_emit(idx, state, finished)

        for t_new, group_indices in pooled_groups.items():
            codes_batch = torch.cat(
                [items[i][1].to(device=device, dtype=torch.long) for i in group_indices],
                dim=0,
            )
            slot_ids = torch.tensor([items[i][0].slot_id for i in group_indices], dtype=torch.long, device=device)
            lengths = torch.tensor([items[i][0].pushed_frames for i in group_indices], dtype=torch.long, device=device)
            hidden_batch = self._run_streaming_trunk_pooled_graphed(codes_batch, slot_ids, lengths)
            specs_batch = self.head.spectra(hidden_batch.transpose(1, 2).contiguous())
            for local_idx, orig_idx in enumerate(group_indices):
                state, _, finished = items[orig_idx]
                item_specs = [s[local_idx : local_idx + 1] for s in specs_batch]
                state.append_spectra(item_specs, t_new)
                _queue_emit(orig_idx, state, finished)

        if pending_emit:
            self._finalize_emit_batch(pending_emit, results)

        return [r if r is not None else torch.zeros((0,), dtype=torch.float32, device=device) for r in results]

    @torch.no_grad()
    def decode_streaming_chunk(
        self,
        state: Zonos3StreamState,
        new_codes: torch.Tensor,
        *,
        finished: bool,
    ) -> torch.Tensor:
        """Advance a stream's causal state by ``new_codes (1, 10, T_new)`` and emit stable 44.1 kHz samples."""
        return self.decode_streaming_batch([(state, new_codes, finished)])[0]


class Zonos3CodecDecoderStage(nn.Module):
    """Stage-1 vLLM-Omni generation model wrapping ``Zonos3CodecDecoder`` for async-chunk streaming."""

    have_multimodal_outputs = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        self.decoder: Zonos3CodecDecoder | None = None
        self._stream_states: dict[str, Zonos3StreamState] = {}
        self.sample_rate = SAMPLE_RATE_HZ

    def load_weights(self, weights: object) -> set[str]:
        hf_cfg = self.vllm_config.model_config.hf_config
        model_path = self.vllm_config.model_config.model
        codec_dir = resolve_codec_directory(
            model_path,
            explicit_codec_path=getattr(hf_cfg, "codec_path", None),
            audio_tokenizer_name_or_path=getattr(hf_cfg, "audio_tokenizer_name_or_path", None),
        )
        device = torch.device(current_omni_platform.device_type)
        if codec_dir is None:
            raise FileNotFoundError(
                f"Could not locate ZAC-1 codec weights for {model_path}. "
                "Provide `codec_path` via --hf-overrides or ensure Zyphra/ZAC-1-hf is cached."
            )
        self.decoder = Zonos3CodecDecoder.from_artifact(codec_dir, device)
        max_num_seqs = getattr(
            getattr(self.vllm_config, "scheduler_config", None), "max_num_seqs", MAX_STREAM_POOL_SLOTS
        )
        self.decoder.init_stream_pool(max_slots=int(max_num_seqs))
        self.decoder.warmup_stream_graphs(batch_sizes=(1, 4, 16))
        logger.info("Loaded Zonos3 ZAC-1 codec decoder from %s on %s", codec_dir, device)
        return set(self.state_dict().keys())

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros((input_ids.shape[0], 1), dtype=torch.float32, device=input_ids.device)

    def compute_logits(self, hidden_states: torch.Tensor | OmniOutput, sampling_metadata: object = None) -> None:
        del hidden_states, sampling_metadata
        return None

    def on_requests_finished(self, finished_req_ids: set[str] | list[str]) -> None:
        for req_id in finished_req_ids:
            state = self._stream_states.pop(req_id, None)
            if state is not None and self.decoder is not None:
                self.decoder.release_stream_state(state)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict[str, object]] | None = None,
        model_intermediate_buffer: list[dict[str, object]] | None = None,
        seq_token_counts: list[int] | None = None,
    ) -> OmniOutput:
        del input_ids, positions, intermediate_tensors, inputs_embeds, model_intermediate_buffer, seq_token_counts
        if self.decoder is None:
            raise RuntimeError("Zonos3CodecDecoderStage weights have not been loaded.")
        if not runtime_additional_information:
            return OmniOutput(text_hidden_states=None, multimodal_outputs={"model_outputs": [], "sr": []})

        num_reqs = len(runtime_additional_information)
        outputs: list[torch.Tensor | None] = [None] * num_reqs
        sample_rates: list[torch.Tensor] = [torch.tensor(self.sample_rate, dtype=torch.int64) for _ in range(num_reqs)]
        stream_indices: list[int] = []
        stream_req_ids: list[str] = []
        stream_items: list[tuple[Zonos3StreamState, torch.Tensor, bool]] = []

        for idx, req_info in enumerate(runtime_additional_information):
            codes_obj = req_info.get("codes.audio")
            nested_codes = req_info.get("codes")
            if codes_obj is None and isinstance(nested_codes, dict):
                codes_obj = nested_codes.get("audio")
            meta_obj = req_info.get("meta")
            raw_finished = req_info.get(
                "meta.finished", meta_obj.get("finished", True) if isinstance(meta_obj, dict) else True
            )
            finished = bool(raw_finished.item()) if isinstance(raw_finished, torch.Tensor) else bool(raw_finished)
            req_id = str(
                req_info.get(
                    "meta.request_id",
                    meta_obj.get("request_id", f"req-{idx}") if isinstance(meta_obj, dict) else f"req-{idx}",
                )
            )
            if not isinstance(codes_obj, torch.Tensor):
                outputs[idx] = torch.zeros((0,), dtype=torch.float32)
                continue

            codes = codes_obj.transpose(0, 1).unsqueeze(0) if codes_obj.ndim == 2 else codes_obj
            if codes.shape[-1] == 0 and req_id not in self._stream_states:
                outputs[idx] = torch.zeros((0,), dtype=torch.float32)
            elif finished and req_id not in self._stream_states:
                outputs[idx] = self.decoder.decode(codes)[0]
            else:
                state = self._stream_states.get(req_id)
                if state is None:
                    state = self.decoder.create_stream_state()
                    self._stream_states[req_id] = state
                stream_indices.append(idx)
                stream_req_ids.append(req_id)
                stream_items.append((state, codes, finished))

        if stream_items:
            stream_audios = self.decoder.decode_streaming_batch(stream_items)
            for idx, req_id, (state, _, finished), audio in zip(
                stream_indices, stream_req_ids, stream_items, stream_audios, strict=True
            ):
                outputs[idx] = audio
                if finished:
                    self._stream_states.pop(req_id, None)
                    self.decoder.release_stream_state(state)

        final_outputs = [out if out is not None else torch.zeros((0,), dtype=torch.float32) for out in outputs]
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={"model_outputs": final_outputs, "sr": sample_rates},
        )

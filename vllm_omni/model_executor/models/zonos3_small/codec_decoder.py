# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3 ZAC-1 streaming audio codec decoder and Stage-1 model wrapper."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from torch import nn
from torch.nn.attention import sdpa_kernel
from vllm.logger import init_logger
from vllm.transformers_utils.repo_utils import try_to_load_from_cache

from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.model_executor.models.zonos3_small.codec_layers import (
    CODEC_ATTENTION_BACKENDS,
    CONVNEXT_KERNEL_SIZE,
    ISTFT_FFT_SIZES,
    ISTFT_HOP_SAMPLES,
    ISTFT_MIXER_KERNEL_SIZE,
    ConvNeXtBlock,
    FactorizedVectorQuantizer,
    IstftHead,
    ProjectedTransformer,
    TransformerStageSpec,
    convnext_stack,
    patch_up,
    rotary_tables,
    sinc_resample,
)
from vllm_omni.model_executor.models.zonos3_small.constants import (
    CODEBOOK_SIZE,
    DEFAULT_AUDIO_TOKENIZER_REPO,
    NUM_CODEBOOKS,
    SAMPLE_RATE_HZ,
)
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

BOUNDARY_HOLDBACK_FRAMES = 1
EXTERNAL_RESAMPLE_RATIO = 735
INTERNAL_RESAMPLE_RATIO = 736
TO_EXTERNAL_KERNEL_TAPS = 770
EXTERNAL_SAMPLES_PER_FRAME = 2940
INTERNAL_SAMPLES_PER_FRAME = 2944

LATENT_DIMENSION = 1024
SEMANTIC_DIMENSION = 768
CONVNEXT_HIDDEN_DIMENSION = 2048
CONVNEXT_DEPTH = 4
RESIDUAL_CODEBOOK_COUNT = NUM_CODEBOOKS - 1
STAGE_PATCH_SIZE = 2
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

SMALL_STAGE = TransformerStageSpec(
    input_dimension=768,
    model_dimension=768,
    output_dimension=384,
    head_count=12,
    layer_count=12,
    feedforward_dimension=3072,
    context_frames=480,
)
LARGE_STAGE = TransformerStageSpec(
    input_dimension=1280,
    model_dimension=1280,
    output_dimension=1024,
    head_count=20,
    layer_count=32,
    feedforward_dimension=5120,
    context_frames=150,
)
DECODER_TRANSFORMER_STAGES: tuple[TransformerStageSpec, ...] = (
    replace(LARGE_STAGE, input_dimension=1024, output_dimension=1280),
    replace(SMALL_STAGE, input_dimension=640, output_dimension=768, context_frames=300),
    replace(SMALL_STAGE, input_dimension=384, output_dimension=768),
    replace(SMALL_STAGE, input_dimension=384, output_dimension=768),
    replace(SMALL_STAGE, input_dimension=384, output_dimension=None),
)

DECODER_FILE = "codec_decoder.safetensors"
DECODER_GRAPH_FRAME_MULTIPLE = 8
MAX_DECODER_GRAPH_FRAMES = 256
STREAM_GRAPH_CHUNK_SIZES: tuple[int, ...] = (2, 4, 6, 8, 16, 24)
STREAM_GRAPH_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
MAX_STREAM_POOL_SLOTS = 32
_UNSET_SLOT_POS = -1_000_000


def resolve_codec_directory(
    model_path: str | Path,
    *,
    explicit_codec_path: str | None = None,
    audio_tokenizer_name_or_path: str | None = None,
) -> Path | None:
    """Resolve the local ZAC-1 codec directory in priority order.

    1. ``explicit_codec_path`` (e.g., from ``hf_overrides`` / ``codec_path``)
    2. Local subdirectories inside ``model_path`` (``model_path``, ``codec/``, ``autoencoder/``)
    3. ``audio_tokenizer_name_or_path`` from ``processor_config.json`` or default ``Zyphra/ZAC-1-hf``
       via ``vllm.transformers_utils.repo_utils.try_to_load_from_cache``.
    """
    candidates: list[Path] = []
    if explicit_codec_path:
        candidates.append(Path(explicit_codec_path))
    env_codec_path = os.environ.get("ZONOS3_CODEC_PATH")
    if env_codec_path:
        candidates.append(Path(env_codec_path))

    base = Path(model_path)
    if base.exists():
        candidates.extend([base, base / "zonos3", base / "codec", base / "autoencoder"])
        proc_cfg = base / "processor_config.json"
        if proc_cfg.is_file() and not audio_tokenizer_name_or_path:
            try:
                data = json.loads(proc_cfg.read_text(encoding="utf-8"))
                tok_cfg = data.get("audio_tokenizer")
                if isinstance(tok_cfg, dict):
                    audio_tokenizer_name_or_path = tok_cfg.get("audio_tokenizer_name_or_path")
            except (OSError, ValueError):
                logger.debug("Could not parse processor_config.json at %s", proc_cfg)

    for cand in candidates:
        if (cand / DECODER_FILE).is_file() or (cand / "autoencoder" / "generator.pt").is_file():
            return cand

    repo_id = audio_tokenizer_name_or_path or DEFAULT_AUDIO_TOKENIZER_REPO
    repo_path = Path(repo_id)
    if repo_path.is_dir():
        return repo_path
    cached = try_to_load_from_cache(repo_id, DECODER_FILE)
    if isinstance(cached, str) and Path(cached).is_file():
        return Path(cached).parent
    try:
        from vllm_omni.transformers_utils.repo_utils import hf_api

        downloaded = hf_api().snapshot_download(
            repo_id=repo_id,
            allow_patterns=[
                DECODER_FILE,
                "codec_encoder.safetensors",
                "teacher.safetensors",
                "*.json",
            ],
        )
        dl_path = Path(downloaded)
        if (dl_path / DECODER_FILE).is_file():
            return dl_path
    except (OSError, ValueError) as exc:
        logger.debug("Could not download ZAC-1 codec repo %s: %s", repo_id, exc)
    return None


class SemanticResidualQuantizer(nn.Module):
    """One semantic codebook decoded through a ConvNeXt head plus nine residual codebooks."""

    def __init__(self) -> None:
        super().__init__()
        self.semantic_quantizer = FactorizedVectorQuantizer(SEMANTIC_DIMENSION, CODEBOOK_SIZE)
        self.residual_quantizers = nn.ModuleList(
            FactorizedVectorQuantizer(LATENT_DIMENSION, CODEBOOK_SIZE) for _ in range(RESIDUAL_CODEBOOK_COUNT)
        )
        self.semantic_head = nn.Sequential(
            *(ConvNeXtBlock(SEMANTIC_DIMENSION, CONVNEXT_HIDDEN_DIMENSION) for _ in range(CONVNEXT_DEPTH)),
            nn.Conv1d(SEMANTIC_DIMENSION, LATENT_DIMENSION, 1),
        )

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Map ``(B, 10, T)`` codes to ``(B, 1024, T)`` acoustic latent."""
        latent = self.semantic_head[-1](
            convnext_stack(self.semantic_head[:-1], self.semantic_quantizer.decode(codes[:, 0])).transpose(1, 2)
        )
        for codebook_index, residual_quantizer in enumerate(self.residual_quantizers):
            latent = latent + residual_quantizer.decode(codes[:, codebook_index + 1])
        return latent

    def encode_residual(self, latent: torch.Tensor, semantic_prediction: torch.Tensor) -> torch.Tensor:
        """Quantize ``latent - semantic_prediction`` into ``(B, 9, T)`` residual codes in FP32."""
        residual = latent.float() - semantic_prediction.float()
        residual_codes: list[torch.Tensor] = []
        for residual_quantizer in self.residual_quantizers:
            codes, quantized = residual_quantizer.encode(residual)
            residual_codes.append(codes)
            residual = residual - quantized
        return torch.stack(residual_codes, dim=1)


def _convnext_step(
    block: ConvNeXtBlock,
    x: torch.Tensor,
    history: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run causal ``ConvNeXtBlock`` on ``x (B, C, T)`` with ``history (B, C, K-1)`` -> ``(out, new_history)``."""
    pad = CONVNEXT_KERNEL_SIZE - 1
    full = torch.cat((history.to(x.dtype), x), dim=-1)
    conv_out = F.conv1d(full, block.dwconv.weight, block.dwconv.bias, groups=block.dwconv.groups)
    out = block.add_pointwise(x, conv_out)
    new_hist = full[..., -pad:].detach()
    return out, new_hist


class _StreamKVPool:
    """Preallocated slot pool for batched ring-buffer streaming ZAC-1 decoding."""

    def __init__(
        self,
        decoder: Zonos3CodecDecoder,
        max_slots: int,
        device: torch.device,
        compute_dtype: torch.dtype,
    ) -> None:
        self.max_slots = max_slots
        self.scratch_slot = max_slots
        total_slots = max_slots + 1
        pad = CONVNEXT_KERNEL_SIZE - 1
        self.sem_hist = torch.zeros(
            CONVNEXT_DEPTH, total_slots, SEMANTIC_DIMENSION, pad, device=device, dtype=torch.float32
        )
        self.head_hist = torch.zeros(
            len(decoder.head.blocks), total_slots, 768, pad, device=device, dtype=compute_dtype
        )
        self.stage_k: list[torch.Tensor] = []
        self.stage_v: list[torch.Tensor] = []
        self.slot_pos: list[torch.Tensor] = []
        for stage in decoder.transformer_stages:
            spec = stage.spec
            hd = spec.model_dimension // spec.head_count
            self.stage_k.append(
                torch.zeros(
                    spec.layer_count,
                    total_slots,
                    spec.head_count,
                    spec.context_frames,
                    hd,
                    device=device,
                    dtype=compute_dtype,
                )
            )
            self.stage_v.append(
                torch.zeros(
                    spec.layer_count,
                    total_slots,
                    spec.head_count,
                    spec.context_frames,
                    hd,
                    device=device,
                    dtype=compute_dtype,
                )
            )
            self.slot_pos.append(
                torch.full((total_slots, spec.context_frames), _UNSET_SLOT_POS, device=device, dtype=torch.long)
            )
        self.free_slots: list[int] = list(range(max_slots - 1, -1, -1))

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


@dataclass(kw_only=True)
class _StreamGraph:
    graph: torch.cuda.CUDAGraph
    codes: torch.Tensor
    slot_ids: torch.Tensor
    lengths: torch.Tensor
    hidden_states: torch.Tensor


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
        self.sem_hist: list[torch.Tensor] = []
        self.head_hist: list[torch.Tensor] = []
        self.stage_k: list[torch.Tensor] = []
        self.stage_v: list[torch.Tensor] = []
        self.slot_pos: list[torch.Tensor] = []
        if slot_id < 0:
            pad = CONVNEXT_KERNEL_SIZE - 1
            self.sem_hist = [
                torch.zeros(1, SEMANTIC_DIMENSION, pad, device=device, dtype=torch.float32)
                for _ in range(CONVNEXT_DEPTH)
            ]
            self.head_hist = [
                torch.zeros(1, 768, pad, device=device, dtype=compute_dtype) for _ in range(len(decoder.head.blocks))
            ]
            for stage in decoder.transformer_stages:
                spec = stage.spec
                hd = spec.model_dimension // spec.head_count
                self.stage_k.append(
                    torch.zeros(
                        spec.layer_count,
                        1,
                        spec.head_count,
                        spec.context_frames,
                        hd,
                        device=device,
                        dtype=compute_dtype,
                    )
                )
                self.stage_v.append(
                    torch.zeros(
                        spec.layer_count,
                        1,
                        spec.head_count,
                        spec.context_frames,
                        hd,
                        device=device,
                        dtype=compute_dtype,
                    )
                )
                self.slot_pos.append(
                    torch.full((1, spec.context_frames), _UNSET_SLOT_POS, device=device, dtype=torch.long)
                )
        self.spectra: list[torch.Tensor] = []
        self.spectra_first_head_frame = 0
        self.pushed_frames = 0
        self.emitted_samples = 0


@dataclass(kw_only=True)
class _CodecGraph:
    graph: torch.cuda.CUDAGraph
    codes: torch.Tensor
    hidden_states: torch.Tensor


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
        latent = self.quantizer.decode(codes).to(self._compute_dtype)
        hidden = latent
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
            _ = self._run_trunk(static_codes)
            current_omni_platform.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out = self._run_trunk(static_codes)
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
        internal_wav = self.head(hidden)
        external_wav = sinc_resample(
            internal_wav.float(),
            self.to_external_kernel.float(),
            INTERNAL_RESAMPLE_RATIO,
            EXTERNAL_RESAMPLE_RATIO,
        )
        if self.headroom_gain != 1.0:
            external_wav = external_wav * self.headroom_gain
        return external_wav

    def _run_streaming_trunk_pooled(
        self,
        codes: torch.Tensor,
        slot_ids: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Batched ring-buffer trunk step on ``_StreamKVPool`` (static shapes, CUDA-graph safe)."""
        pool = self._stream_pool
        assert pool is not None
        batch_size, _, t_frames = codes.shape
        device = codes.device
        compute_dtype = self._compute_dtype

        sem = self.quantizer.semantic_quantizer.decode(codes[:, 0])
        for idx, block in enumerate(self.quantizer.semantic_head[:-1]):
            hist = pool.sem_hist[idx].index_select(0, slot_ids)
            sem, new_hist = _convnext_step(block, sem, hist)
            pool.sem_hist[idx].index_copy_(0, slot_ids, new_hist)
        latent = self.quantizer.semantic_head[-1](sem)
        for cb_idx, res_q in enumerate(self.quantizer.residual_quantizers):
            latent = latent + res_q.decode(codes[:, cb_idx + 1])

        hidden = latent.to(compute_dtype)
        for s_idx, stage in enumerate(self.transformer_stages):
            x = stage.input_proj(hidden.transpose(1, 2))
            scale = 1 << s_idx
            t_s = t_frames * scale
            stage_len = lengths * scale
            spec = stage.spec
            hd = spec.model_dimension // spec.head_count
            ctx = spec.context_frames
            write_pos = stage_len[:, None] + torch.arange(t_s, device=device, dtype=torch.long)[None, :]
            rot_cos, rot_sin = rotary_tables(write_pos.float(), hd)
            rot_cos = rot_cos.unsqueeze(1)
            rot_sin = rot_sin.unsqueeze(1)
            write_idx = write_pos % ctx

            cur_pos = pool.slot_pos[s_idx].index_select(0, slot_ids)
            cur_pos.scatter_(1, write_idx, write_pos)
            pool.slot_pos[s_idx].index_copy_(0, slot_ids, cur_pos)

            q_pos = write_pos[:, :, None]
            k_pos = cur_pos[:, None, :]
            allowed = (k_pos <= q_pos) & (k_pos > q_pos - ctx) & (k_pos >= 0)
            attn_mask = torch.where(allowed, 0.0, float("-inf")).to(compute_dtype)[:, None, :, :]

            slot_idx_2d = slot_ids[:, None]
            stage_k = pool.stage_k[s_idx]
            stage_v = pool.stage_v[s_idx]
            for l_idx, layer in enumerate(stage.layers):
                q, k, v = layer.rotated_qkv(x, rot_cos, rot_sin)
                layer_k = stage_k[l_idx]
                layer_v = stage_v[l_idx]
                layer_k[slot_idx_2d, :, write_idx] = k.transpose(1, 2)
                layer_v[slot_idx_2d, :, write_idx] = v.transpose(1, 2)
                k_cache = layer_k.index_select(0, slot_ids)
                v_cache = layer_v.index_select(0, slot_ids)
                with sdpa_kernel(CODEC_ATTENTION_BACKENDS):
                    attn_out = F.scaled_dot_product_attention(q, k_cache, v_cache, attn_mask=attn_mask)
                x = layer.add_attention(x, attn_out.transpose(1, 2).reshape(batch_size, t_s, spec.model_dimension))
            if stage.output_proj is not None:
                x = stage.output_proj(x)
            hidden = x.transpose(1, 2).contiguous()
            if s_idx < len(self.transformer_stages) - 1:
                hidden = patch_up(hidden, STAGE_PATCH_SIZE)

        for idx, block in enumerate(self.head.blocks):
            hist = pool.head_hist[idx].index_select(0, slot_ids)
            hidden, new_hist = _convnext_step(block, hidden, hist)
            pool.head_hist[idx].index_copy_(0, slot_ids, new_hist)
        return hidden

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
            return self._run_streaming_trunk_pooled(codes, slot_ids, lengths)

        b_bucket = next(b for b in STREAM_GRAPH_BATCH_SIZES if b >= batch_size)
        key = (b_bucket, t_frames)
        entry = self._stream_graphs.get(key)
        if entry is None:
            if self._stream_graph_pool is None:
                self._stream_graph_pool = torch.cuda.graph_pool_handle()
            static_codes = torch.zeros((b_bucket, NUM_CODEBOOKS, t_frames), dtype=torch.long, device=device)
            static_slots = torch.full((b_bucket,), pool.scratch_slot, dtype=torch.long, device=device)
            static_lengths = torch.zeros((b_bucket,), dtype=torch.long, device=device)
            _ = self._run_streaming_trunk_pooled(static_codes, static_slots, static_lengths)
            current_omni_platform.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._stream_graph_pool):
                static_out = self._run_streaming_trunk_pooled(static_codes, static_slots, static_lengths)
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

    def _run_streaming_trunk_local(self, state: Zonos3StreamState, codes: torch.Tensor) -> torch.Tensor:
        """Single-stream ring-buffer trunk fallback (CPU or unpooled state)."""
        device = codes.device
        compute_dtype = self._compute_dtype
        t_frames = codes.shape[-1]

        sem = self.quantizer.semantic_quantizer.decode(codes[:, 0])
        for idx, block in enumerate(self.quantizer.semantic_head[:-1]):
            sem, state.sem_hist[idx] = _convnext_step(block, sem, state.sem_hist[idx])
        latent = self.quantizer.semantic_head[-1](sem)
        for cb_idx, res_q in enumerate(self.quantizer.residual_quantizers):
            latent = latent + res_q.decode(codes[:, cb_idx + 1])

        hidden = latent.to(compute_dtype)
        for s_idx, stage in enumerate(self.transformer_stages):
            x = stage.input_proj(hidden.transpose(1, 2))
            scale = 1 << s_idx
            t_s = t_frames * scale
            stage_len = state.pushed_frames * scale
            spec = stage.spec
            hd = spec.model_dimension // spec.head_count
            ctx = spec.context_frames
            write_pos = torch.arange(stage_len, stage_len + t_s, device=device, dtype=torch.long)[None, :]
            rot_cos, rot_sin = rotary_tables(write_pos.float(), hd)
            rot_cos = rot_cos.unsqueeze(1)
            rot_sin = rot_sin.unsqueeze(1)
            write_idx = write_pos % ctx

            cur_pos = state.slot_pos[s_idx]
            cur_pos.scatter_(1, write_idx, write_pos)
            q_pos = write_pos[:, :, None]
            k_pos = cur_pos[:, None, :]
            allowed = (k_pos <= q_pos) & (k_pos > q_pos - ctx) & (k_pos >= 0)
            attn_mask = torch.where(allowed, 0.0, float("-inf")).to(compute_dtype)[:, None, :, :]

            idx_4d = write_idx[:, None, :, None].expand(1, spec.head_count, t_s, hd)
            stage_k = state.stage_k[s_idx]
            stage_v = state.stage_v[s_idx]
            for l_idx, layer in enumerate(stage.layers):
                q, k, v = layer.rotated_qkv(x, rot_cos, rot_sin)
                stage_k[l_idx].scatter_(2, idx_4d, k)
                stage_v[l_idx].scatter_(2, idx_4d, v)
                with sdpa_kernel(CODEC_ATTENTION_BACKENDS):
                    attn_out = F.scaled_dot_product_attention(q, stage_k[l_idx], stage_v[l_idx], attn_mask=attn_mask)
                x = layer.add_attention(x, attn_out.transpose(1, 2).reshape(1, t_s, spec.model_dimension))
            if stage.output_proj is not None:
                x = stage.output_proj(x)
            hidden = x.transpose(1, 2).contiguous()
            if s_idx < len(self.transformer_stages) - 1:
                hidden = patch_up(hidden, STAGE_PATCH_SIZE)

        for idx, block in enumerate(self.head.blocks):
            hidden, state.head_hist[idx] = _convnext_step(block, hidden, state.head_hist[idx])
        return hidden

    def _append_spectra_and_emit(
        self,
        state: Zonos3StreamState,
        new_specs: list[torch.Tensor] | None,
        new_frames: int,
        *,
        finished: bool,
    ) -> torch.Tensor:
        device = self.to_external_kernel.device
        if new_specs is not None and new_frames > 0:
            if not state.spectra:
                state.spectra = new_specs
            else:
                state.spectra = [
                    torch.cat((old, cur), dim=-1) for old, cur in zip(state.spectra, new_specs, strict=True)
                ]
            state.pushed_frames += new_frames

        stable_frames = state.pushed_frames if finished else max(0, state.pushed_frames - BOUNDARY_HOLDBACK_FRAMES)
        target_samples = stable_frames * EXTERNAL_SAMPLES_PER_FRAME
        if target_samples <= state.emitted_samples or not state.spectra:
            return torch.zeros((0,), dtype=torch.float32, device=device)

        total_head_frames = state.spectra[0].shape[-1]
        internal = self.head.synthesize(state.spectra, total_head_frames * ISTFT_HOP_SAMPLES)
        external = sinc_resample(
            internal.float(),
            self.to_external_kernel.float(),
            INTERNAL_RESAMPLE_RATIO,
            EXTERNAL_RESAMPLE_RATIO,
        )[0]
        if self.headroom_gain != 1.0:
            external = external * self.headroom_gain
        offset_samples = (state.spectra_first_head_frame // HEAD_FRAMES_PER_BLOCK) * EXTERNAL_RESAMPLE_RATIO
        start_idx = state.emitted_samples - offset_samples
        end_idx = target_samples - offset_samples
        chunk = external[start_idx:end_idx].contiguous()
        state.emitted_samples = target_samples

        next_block = state.emitted_samples // EXTERNAL_RESAMPLE_RATIO
        keep_from_head = max(0, (next_block - TAIL_CONTEXT_BLOCKS) * HEAD_FRAMES_PER_BLOCK)
        drop = keep_from_head - state.spectra_first_head_frame
        if drop > 0 and drop < total_head_frames:
            state.spectra = [s[..., drop:].contiguous() for s in state.spectra]
            state.spectra_first_head_frame = keep_from_head
        return chunk

    def _append_spectra_only(
        self,
        state: Zonos3StreamState,
        new_specs: list[torch.Tensor] | None,
        new_frames: int,
    ) -> None:
        if new_specs is not None and new_frames > 0:
            if not state.spectra:
                state.spectra = new_specs
            else:
                state.spectra = [
                    torch.cat((old, cur), dim=-1) for old, cur in zip(state.spectra, new_specs, strict=True)
                ]
            state.pushed_frames += new_frames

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
            external = sinc_resample(
                internal.float(),
                self.to_external_kernel.float(),
                INTERNAL_RESAMPLE_RATIO,
                EXTERNAL_RESAMPLE_RATIO,
            )
            if self.headroom_gain != 1.0:
                external = external * self.headroom_gain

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
            target_samples = stable_frames * EXTERNAL_SAMPLES_PER_FRAME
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
                hidden = self._run_streaming_trunk_local(state, codes)
                new_specs = self.head.spectra(hidden.transpose(1, 2).contiguous())
                self._append_spectra_only(state, new_specs, t_new)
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
                self._append_spectra_only(state, item_specs, t_new)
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
            if codes_obj is None and isinstance(req_info.get("codes"), dict):
                codes_obj = req_info["codes"].get("audio")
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

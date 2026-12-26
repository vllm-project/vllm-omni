# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ZAC-1 audio tokenizer, semantic teacher and shared codec layers for Zonos3-Small."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from vllm.logger import init_logger
from vllm.transformers_utils.repo_utils import try_to_load_from_cache

from vllm_omni.model_executor.models.zonos3_small.constants import (
    CODEBOOK_SIZE,
    DEFAULT_AUDIO_TOKENIZER_REPO,
    NUM_CODEBOOKS,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    audio_frames,
)

logger = init_logger(__name__)

DECODER_FILE = "codec_decoder.safetensors"
ENCODER_FILE = "codec_encoder.safetensors"
TEACHER_FILE = "teacher.safetensors"

EXTERNAL_RESAMPLE_RATIO = 735
INTERNAL_RESAMPLE_RATIO = 736
INTERNAL_SAMPLES_PER_FRAME = 2944

LATENT_DIMENSION = 1024
SEMANTIC_DIMENSION = 768
CONVNEXT_HIDDEN_DIMENSION = 2048
CONVNEXT_DEPTH = 4
RESIDUAL_CODEBOOK_COUNT = NUM_CODEBOOKS - 1
STAGE_PATCH_SIZE = 2
CONVNEXT_LAYER_NORM_EPSILON = 1e-6
CONVNEXT_KERNEL_SIZE = 7
CODEBOOK_DIMENSION = 8
TRANSFORMER_LAYER_NORM_EPSILON = 1e-5
ROPE_MAX_PERIOD = 10000.0
LOCAL_ATTENTION_BLOCK_FRAMES = 64
CODEC_ATTENTION_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

TEACHER_HIDDEN_DIMENSION = 1024
TEACHER_SAMPLE_RATE_HZ = 16000
INT16_FULL_SCALE = 32768
TEACHER_WINDOW_SAMPLES = 400
TEACHER_HOP_SAMPLES = 160
TEACHER_FFT_SAMPLES = 512
TEACHER_PREEMPHASIS_COEFFICIENT = 0.97
TEACHER_MEL_FLOOR = 1.192092955078125e-07
TEACHER_NORMALIZATION_EPSILON = 1e-7
TEACHER_FRAME_STACK = 2
SEMANTIC_WINDOW_RATIO = 2.0
FEED_FORWARD_RESIDUAL_SCALE = 0.5
FBANK_WINDOW = "fbank.window"
FBANK_MEL_FILTERS = "fbank.mel_filters"

LANE_FRAMES = 300
LANE_CONTEXT_FRAMES = 150
WAVEFORM_PATCH_SIZE = 23
ENCODER_INPUT_CHANNELS = 64
ENCODER_INPUT_KERNEL_SIZE = 7
ENCODER_BLOCK_SHAPES: tuple[tuple[int, int, int], ...] = ((64, 128, 2), (128, 256, 4))
RESIDUAL_UNIT_DILATIONS: tuple[int, ...] = (1, 3, 9)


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
            allow_patterns=[DECODER_FILE, ENCODER_FILE, TEACHER_FILE, "*.json"],
        )
        dl_path = Path(downloaded)
        if (dl_path / DECODER_FILE).is_file():
            return dl_path
    except (OSError, ValueError) as exc:
        logger.debug("Could not download ZAC-1 codec repo %s: %s", repo_id, exc)
    return None


@dataclass(frozen=True, kw_only=True)
class TransformerStageSpec:
    """Shape specification for one causal local-window projected transformer stage."""

    input_dimension: int
    model_dimension: int
    output_dimension: int | None
    head_count: int
    layer_count: int
    feedforward_dimension: int
    context_frames: int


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
ENCODER_TRANSFORMER_STAGES: tuple[TransformerStageSpec, ...] = (
    replace(SMALL_STAGE, input_dimension=5888),
    SMALL_STAGE,
    SMALL_STAGE,
    replace(SMALL_STAGE, output_dimension=640, context_frames=300),
    LARGE_STAGE,
)


def patch_down(hidden_states: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Fold ``patch_size`` consecutive frames into channels: ``(B, C, T) -> (B, C * p, T / p)``."""
    batch, channels, frames = hidden_states.shape
    patched = hidden_states.reshape(batch, channels, frames // patch_size, patch_size)
    return patched.permute(0, 1, 3, 2).reshape(batch, channels * patch_size, frames // patch_size)


def sinc_kernel(
    orig_freq: int,
    new_freq: int,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
    *,
    phase_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Build Hann-windowed sinc resampling kernel matching torchaudio / ZAC-1 training."""
    gcd = math.gcd(int(orig_freq), int(new_freq))
    orig = int(orig_freq) // gcd
    new = int(new_freq) // gcd
    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    idx = torch.arange(-width, width + orig, dtype=torch.float64)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype=phase_dtype)[:, None, None] / new + idx
    t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    scale = base_freq / orig
    kernels = torch.where(t == 0, torch.ones_like(t), t.sin() / t)
    return (kernels * window * scale).to(torch.float32)


def sinc_resample(
    waveform: torch.Tensor,
    kernel: torch.Tensor,
    input_ratio: int,
    output_ratio: int,
    *,
    use_matmul: bool = False,
) -> torch.Tensor:
    """Polyphase resample ``(B, samples)`` by ``output_ratio / input_ratio`` with a fixed sinc kernel."""
    batch, sample_count = waveform.shape
    kernel_half_width = (kernel.shape[-1] - input_ratio) // 2
    padded = F.pad(waveform, (kernel_half_width, kernel_half_width + input_ratio))
    if use_matmul:
        phases = padded.unfold(-1, kernel.shape[-1], input_ratio) @ kernel[:, 0].t()
    else:
        phases = F.conv1d(padded[:, None], kernel, stride=input_ratio).transpose(1, 2)
    resampled = phases.reshape(batch, -1)
    return resampled[:, : math.ceil(output_ratio * sample_count / input_ratio)]


def scaled_residual(hidden_states: torch.Tensor, update: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Add ``update * scale`` to ``hidden_states`` in float32 accumulation, returning ``hidden_states.dtype``."""
    return (hidden_states.float() + update.float() * scale.float()).to(hidden_states.dtype)


def rotary_tables(positions: torch.Tensor, head_dimension: int) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE cosines and signed sines ``(..., head_dim)`` for float32 ``positions``."""
    frequencies = torch.exp(
        torch.arange(head_dimension // 2, device=positions.device, dtype=torch.float32)
        * (-math.log(ROPE_MAX_PERIOD) * 2 / head_dimension)
    )
    angles = positions[..., None] * frequencies
    rotary_cos = angles.cos().repeat_interleave(2, dim=-1)
    rotary_sine = angles.sin()
    return rotary_cos, torch.stack((-rotary_sine, rotary_sine), dim=-1).flatten(-2)


def apply_codec_rope(x: torch.Tensor, rotary_cos: torch.Tensor, rotary_signed_sin: torch.Tensor) -> torch.Tensor:
    """Apply interleaved RoPE to ``x`` shaped ``(B, H, T, D)`` using ``(T, D)`` cos/signed_sin."""
    xf = x.float()
    swapped = torch.stack((xf[..., 1::2], xf[..., 0::2]), dim=-1).flatten(-2)
    return (xf * rotary_cos + swapped * rotary_signed_sin).to(x.dtype)


def nearest_codes(
    projected: torch.Tensor,
    codebook_columns: torch.Tensor,
    codebook_squares: torch.Tensor,
    codebook_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine-similarity nearest-codebook lookup on ``(B, D, T)`` with straight-through output."""
    batch, dim, frames = projected.shape
    flat = projected.transpose(1, 2).reshape(-1, dim).float()
    normed = F.normalize(flat, dim=-1)
    dists = normed.pow(2).sum(dim=-1, keepdim=True) + codebook_squares[None, :] - 2.0 * (normed @ codebook_columns)
    indices = dists.argmin(dim=-1)
    selected = codebook_weight[indices].to(projected.dtype)
    straight_through = selected.reshape(batch, frames, dim).transpose(1, 2)
    return indices.reshape(batch, frames), straight_through


class CausalConv1d(nn.Conv1d):
    """Conv1d padded on the left so each output depends only on past samples."""

    @property
    def left_padding(self) -> int:
        return (self.kernel_size[0] - 1) * self.dilation[0] - (self.stride[0] - 1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.conv1d(
            F.pad(hidden_states, (self.left_padding, 0)),
            self.weight,
            self.bias,
            stride=self.stride,
            dilation=self.dilation,
            groups=self.groups,
        )


class ConvNeXtBlock(nn.Module):
    """Causal ConvNeXt block on ``(B, C, T)`` without layer scale."""

    def __init__(self, channels: int, hidden_channels: int, kernel: int = CONVNEXT_KERNEL_SIZE) -> None:
        super().__init__()
        self.dwconv = CausalConv1d(channels, channels, kernel, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=CONVNEXT_LAYER_NORM_EPSILON)
        self.pwconv1 = nn.Linear(channels, hidden_channels)
        self.pwconv2 = nn.Linear(hidden_channels, channels)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.add_pointwise(hidden_states, self.dwconv(hidden_states.to(self.dwconv.weight.dtype)))

    def add_pointwise(self, hidden_states: torch.Tensor, convolved_states: torch.Tensor) -> torch.Tensor:
        residual = self.norm(convolved_states.transpose(1, 2).to(self.norm.weight.dtype))
        residual = self.pwconv2(F.gelu(self.pwconv1(residual.to(self.pwconv1.weight.dtype))))
        return hidden_states + residual.transpose(1, 2).to(hidden_states.dtype)


def convnext_stack(blocks: nn.ModuleList | nn.Sequential, hidden_states: torch.Tensor) -> torch.Tensor:
    """Run a sequence of ``ConvNeXtBlock`` modules on ``(B, C, T)`` -> ``(B, T, C)``."""
    x = hidden_states
    for block in blocks:
        x = block(x)
    return x.transpose(1, 2).contiguous()


def stream_convnext(
    blocks: nn.ModuleList | nn.Sequential,
    x: torch.Tensor,
    history: torch.Tensor,
    slot_ids: torch.Tensor | None,
) -> torch.Tensor:
    for block, cache in zip(blocks, history, strict=True):
        prev = cache if slot_ids is None else cache.index_select(0, slot_ids)
        full = torch.cat((prev.to(x.dtype), x), dim=-1)
        conv = block.dwconv
        x = block.add_pointwise(x, F.conv1d(full, conv.weight, conv.bias, groups=conv.groups))
        tail = full[..., -cache.shape[-1] :].detach()
        if slot_ids is None:
            cache.copy_(tail)
        else:
            cache.index_copy_(0, slot_ids, tail)
    return x


class FactorizedVectorQuantizer(nn.Module):
    """Low-dimensional cosine-similarity vector quantizer with in/out projections."""

    def __init__(self, input_dimension: int, codebook_size: int, codebook_dim: int = CODEBOOK_DIMENSION) -> None:
        super().__init__()
        self.in_proj = nn.Conv1d(input_dimension, codebook_dim, 1)
        self.out_proj = nn.Conv1d(codebook_dim, input_dimension, 1)
        self.codebook = nn.Embedding(codebook_size, codebook_dim)
        self.codebook_columns: torch.Tensor | None = None
        self.codebook_squares: torch.Tensor | None = None

    @torch.no_grad()
    def cache_normalized_codebook(self) -> None:
        normalized_entries = F.normalize(self.codebook.weight.float(), dim=-1)
        self.codebook_columns = normalized_entries.t().contiguous()
        self.codebook_squares = normalized_entries.pow(2).sum(1)

    def encode(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.codebook_columns is None or self.codebook_squares is None:
            self.cache_normalized_codebook()
        assert self.codebook_columns is not None and self.codebook_squares is not None
        codes, straight_through = nearest_codes(
            self.in_proj(latent),
            self.codebook_columns,
            self.codebook_squares,
            self.codebook.weight,
        )
        return codes, self.out_proj(straight_through)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        vectors = self.codebook(codes)
        if codes.ndim == 1:
            return F.linear(vectors, self.out_proj.weight.squeeze(-1), self.out_proj.bias)
        return self.out_proj(vectors.transpose(1, 2))


class SemanticResidualQuantizer(nn.Module):
    """One semantic codebook decoded through a ConvNeXt head plus nine residual codebooks."""

    def __init__(
        self,
        n_residual: int = RESIDUAL_CODEBOOK_COUNT,
        codebook_size: int = CODEBOOK_SIZE,
        codebook_dim: int = CODEBOOK_DIMENSION,
        width: int = SEMANTIC_DIMENSION,
        hidden: int = CONVNEXT_HIDDEN_DIMENSION,
        depth: int = CONVNEXT_DEPTH,
        latent_dim: int = LATENT_DIMENSION,
        kernel: int = CONVNEXT_KERNEL_SIZE,
    ) -> None:
        super().__init__()
        self.semantic_quantizer = FactorizedVectorQuantizer(width, codebook_size, codebook_dim)
        self.residual_quantizers = nn.ModuleList(
            FactorizedVectorQuantizer(latent_dim, codebook_size, codebook_dim) for _ in range(n_residual)
        )
        self.semantic_head = nn.Sequential(
            *(ConvNeXtBlock(width, hidden, kernel) for _ in range(depth)),
            nn.Conv1d(width, latent_dim, 1),
        )

    def _semantic_prediction(
        self, sem: torch.Tensor, history: torch.Tensor | None = None, slot_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        blocks, projection = self.semantic_head[:-1], self.semantic_head[-1]
        if history is None:
            sem = convnext_stack(blocks, sem).transpose(1, 2)
        else:
            sem = stream_convnext(blocks, sem, history, slot_ids)
        return projection(sem.to(projection.weight.dtype))

    def decode(
        self,
        codes: torch.Tensor,
        history: torch.Tensor | None = None,
        slot_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map ``(B, 10, T)`` codes to ``(B, 1024, T)`` acoustic latent."""
        sem = self.semantic_quantizer.decode(codes[:, 0])
        latent = self._semantic_prediction(sem, history, slot_ids)
        for index, quantizer in enumerate(self.residual_quantizers, start=1):
            latent = latent + quantizer.decode(codes[:, index])
        return latent

    def encode(self, latent: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        sem_codes, sem_q = self.semantic_quantizer.encode(semantic.float())
        residual = latent.float() - self._semantic_prediction(sem_q).float()
        codes = [sem_codes]
        for quantizer in self.residual_quantizers:
            indices, quantized = quantizer.encode(residual)
            codes.append(indices)
            residual = residual - quantized
        return torch.stack(codes, dim=1)


def local_window_mask(
    frame_count: int, context_frames: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor | None:
    """Additive local-window block mask for ``ProjectedTransformerLayer``, or None if full causal."""
    if frame_count <= context_frames:
        return None
    block_frames = LOCAL_ATTENTION_BLOCK_FRAMES
    block_count = -(-frame_count // block_frames)
    leading_frames = context_frames - 1
    window_frames = leading_frames + block_frames
    q_pos = torch.arange(block_frames, device=device)[:, None] + leading_frames
    k_pos = torch.arange(window_frames, device=device)[None, :]
    allowed = (k_pos <= q_pos) & (k_pos > q_pos - context_frames)
    block_offsets = torch.arange(block_count, device=device)[:, None, None] * block_frames
    abs_k = block_offsets + k_pos[None, :, :] - leading_frames
    allowed = allowed[None, :, :] & (abs_k >= 0) & (abs_k < frame_count)
    mask = torch.full((block_count, block_frames, window_frames), float("-inf"), device=device, dtype=dtype)
    mask.masked_fill_(allowed, 0.0)
    return mask


class ProjectedTransformerLayer(nn.Module):
    """Pre-norm causal local-window transformer layer with layer scale and GELU FFN."""

    def __init__(self, model_dimension: int, head_count: int, feedforward_dimension: int) -> None:
        super().__init__()
        self.head_count = head_count
        self.norm1 = nn.LayerNorm(model_dimension, eps=TRANSFORMER_LAYER_NORM_EPSILON)
        self.qkv = nn.Linear(model_dimension, 3 * model_dimension, bias=False)
        self.attention_out = nn.Linear(model_dimension, model_dimension, bias=False)
        self.attention_scale = nn.Parameter(torch.empty(model_dimension))
        self.norm2 = nn.LayerNorm(model_dimension, eps=TRANSFORMER_LAYER_NORM_EPSILON)
        self.ffn_input = nn.Linear(model_dimension, feedforward_dimension, bias=False)
        self.ffn_output = nn.Linear(feedforward_dimension, model_dimension, bias=False)
        self.ffn_scale = nn.Parameter(torch.empty(model_dimension))

    def rotated_qkv(
        self,
        hidden_states: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_signed_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, frame_count, model_dimension = hidden_states.shape
        head_dim = model_dimension // self.head_count
        normed = self.norm1(hidden_states.to(self.norm1.weight.dtype)).to(self.qkv.weight.dtype)
        qkv = self.qkv(normed).reshape(batch_size, frame_count, 3, self.head_count, head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = apply_codec_rope(q, rotary_cos, rotary_signed_sin)
        k = apply_codec_rope(k, rotary_cos, rotary_signed_sin)
        return q, k, v

    def add_attention(self, hidden_states: torch.Tensor, attention_output: torch.Tensor) -> torch.Tensor:
        hidden_states = scaled_residual(hidden_states, self.attention_out(attention_output), self.attention_scale)
        normed2 = self.norm2(hidden_states.to(self.norm2.weight.dtype)).to(self.ffn_input.weight.dtype)
        feedforward = self.ffn_output(F.gelu(self.ffn_input(normed2)))
        return scaled_residual(hidden_states, feedforward, self.ffn_scale)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_signed_sin: torch.Tensor,
        window_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch_size, frame_count, model_dimension = hidden_states.shape
        head_dim = model_dimension // self.head_count
        q, k, v = self.rotated_qkv(hidden_states, rotary_cos, rotary_signed_sin)
        if window_mask is None:
            with sdpa_kernel(CODEC_ATTENTION_BACKENDS):
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_out = attn_out.transpose(1, 2).reshape(batch_size, frame_count, model_dimension)
        else:
            block_count, block_frames, window_frames = window_mask.shape
            leading_frames = window_frames - block_frames
            padded_frames = block_count * block_frames
            pad_right = padded_frames - frame_count
            q_pad = F.pad(q, (0, 0, 0, pad_right))
            k_pad = F.pad(k, (0, 0, leading_frames, pad_right))
            v_pad = F.pad(v, (0, 0, leading_frames, pad_right))
            with sdpa_kernel(CODEC_ATTENTION_BACKENDS):
                block_attn = F.scaled_dot_product_attention(
                    q_pad.reshape(batch_size * self.head_count, block_count, block_frames, head_dim),
                    k_pad.unfold(2, window_frames, block_frames).transpose(-1, -2).flatten(0, 1),
                    v_pad.unfold(2, window_frames, block_frames).transpose(-1, -2).flatten(0, 1),
                    attn_mask=window_mask,
                )
            attn_out = (
                block_attn.unflatten(0, (batch_size, self.head_count))
                .permute(0, 2, 3, 1, 4)
                .reshape(batch_size, padded_frames, model_dimension)[:, :frame_count]
            )
        return self.add_attention(hidden_states, attn_out)


class ProjectedTransformer(nn.Module):
    """Input projection, causal local-window RoPE transformer, optional output projection."""

    def __init__(self, spec: TransformerStageSpec) -> None:
        super().__init__()
        self.spec = spec
        self.input_proj = nn.Linear(spec.input_dimension, spec.model_dimension, bias=False)
        self.layers = nn.ModuleList(
            ProjectedTransformerLayer(spec.model_dimension, spec.head_count, spec.feedforward_dimension)
            for _ in range(spec.layer_count)
        )
        self.output_proj = (
            nn.Linear(spec.model_dimension, spec.output_dimension, bias=False)
            if spec.output_dimension is not None
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Transform ``(B, C_in, T)`` -> ``(B, C_out, T)``."""
        x = self.input_proj(hidden_states.transpose(1, 2).to(self.input_proj.weight.dtype))
        frame_count = x.shape[1]
        head_dim = self.spec.model_dimension // self.spec.head_count
        positions = torch.arange(frame_count, device=x.device, dtype=torch.float32)
        rot_cos, rot_sin = rotary_tables(positions, head_dim)
        mask = local_window_mask(frame_count, self.spec.context_frames, x.device, x.dtype)
        for layer in self.layers:
            x = layer(x, rot_cos, rot_sin, mask)
        if self.output_proj is not None:
            x = self.output_proj(x)
        return x.transpose(1, 2).contiguous()


class _TeacherSelfAttention(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_size = int(config["hidden_size"])
        self.num_heads = int(config["num_attention_heads"])
        self.head_size = hidden_size // self.num_heads
        self.scaling = self.head_size**-0.5
        self.left_max_position_embeddings = int(config["left_max_position_embeddings"])
        self.right_max_position_embeddings = int(config["right_max_position_embeddings"])
        self.query_key_value_weight = nn.Parameter(torch.empty(3 * hidden_size, hidden_size), requires_grad=False)
        self.query_key_value_bias = nn.Parameter(torch.empty(3 * hidden_size), requires_grad=False)
        self.distance_embedding = nn.Embedding(
            self.left_max_position_embeddings + self.right_max_position_embeddings + 1, self.head_size
        )
        self.linear_out = nn.Linear(hidden_size, hidden_size)


class _Wav2Vec2BertTeacher(nn.Module):
    """Use the Transformers encoder with ZAC-1's fused QKV checkpoint layout."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        from transformers import Wav2Vec2BertConfig
        from transformers.models.wav2vec2_bert.modeling_wav2vec2_bert import (
            Wav2Vec2BertEncoder,
            Wav2Vec2BertFeatureProjection,
        )

        cfg = Wav2Vec2BertConfig(
            hidden_size=config["hidden_size"],
            num_hidden_layers=config["num_hidden_layers"],
            num_attention_heads=config["num_attention_heads"],
            intermediate_size=config["intermediate_size"],
            hidden_act="silu",
            layer_norm_eps=config["layer_norm_eps"],
            feature_projection_input_dim=config["feature_projection_input_dim"],
            conv_depthwise_kernel_size=config["conv_depthwise_kernel_size"],
        )
        self.feature_projection = Wav2Vec2BertFeatureProjection(cfg)
        self.encoder = Wav2Vec2BertEncoder(cfg)
        for layer in self.encoder.layers:
            layer.self_attn = _TeacherSelfAttention(config)


def _apply_ln(x: torch.Tensor, ln: nn.LayerNorm, out_dtype: torch.dtype) -> torch.Tensor:
    return F.layer_norm(x.float(), ln.normalized_shape, ln.weight.float(), ln.bias.float(), ln.eps).to(out_dtype)


class W2vBertSemanticFeatures(nn.Module):
    """Frozen bf16 w2v-BERT teacher mapping 44.1 kHz waveforms to 15 fps semantic features."""

    def __init__(
        self,
        teacher: _Wav2Vec2BertTeacher,
        fbank_window: torch.Tensor,
        fbank_mel_filters: torch.Tensor,
        input_sample_rate_hz: int = SAMPLE_RATE_HZ,
    ) -> None:
        super().__init__()
        self.input_sample_rate_hz = input_sample_rate_hz
        sample_indices = torch.arange(TEACHER_WINDOW_SAMPLES)
        freq_indices = torch.arange(TEACHER_FFT_SAMPLES // 2 + 1)
        phases = (
            2 * math.pi * (sample_indices[:, None] * freq_indices % TEACHER_FFT_SAMPLES).double() / TEACHER_FFT_SAMPLES
        )
        self.register_buffer(
            "windowed_fourier_basis",
            fbank_window.double()[:, None] * torch.cat([phases.cos(), phases.sin()], dim=1),
            persistent=False,
        )
        self.register_buffer("mel_filters", fbank_mel_filters.double(), persistent=False)
        self.teacher = teacher
        self.teacher_resample_kernel = sinc_kernel(input_sample_rate_hz, TEACHER_SAMPLE_RATE_HZ)

    @classmethod
    def from_artifact(
        cls,
        codec_dir: str | Path,
        device: torch.device | str,
        input_sample_rate_hz: int = SAMPLE_RATE_HZ,
    ) -> W2vBertSemanticFeatures:
        codec_dir = Path(codec_dir)
        teacher_file = codec_dir / TEACHER_FILE
        config_file = codec_dir / "config.json"
        if not teacher_file.is_file() or not config_file.is_file():
            raise FileNotFoundError(f"Expected {TEACHER_FILE} and config.json in {codec_dir}")
        teacher_cfg = json.loads(config_file.read_text())["teacher"]
        state = load_safetensors(str(teacher_file), device="cpu")
        window = state.pop(FBANK_WINDOW)
        mel_filters = state.pop(FBANK_MEL_FILTERS)
        with torch.device("meta"):
            teacher = _Wav2Vec2BertTeacher(teacher_cfg)
        teacher.load_state_dict(state, strict=True, assign=True)
        module = cls(teacher, window, mel_filters, input_sample_rate_hz)
        return module.to(device).eval().requires_grad_(False)

    def teacher_waveform(self, waveform_cpu: torch.Tensor) -> torch.Tensor:
        gcd = math.gcd(self.input_sample_rate_hz, TEACHER_SAMPLE_RATE_HZ)
        return sinc_resample(
            waveform_cpu,
            self.teacher_resample_kernel,
            self.input_sample_rate_hz // gcd,
            TEACHER_SAMPLE_RATE_HZ // gcd,
        )

    def filterbank_features(self, teacher_waveform: torch.Tensor) -> torch.Tensor:
        frames = (teacher_waveform[0].double() * INT16_FULL_SCALE).unfold(
            0, TEACHER_WINDOW_SAMPLES, TEACHER_HOP_SAMPLES
        )
        frames = frames - frames.mean(1, keepdim=True)
        frames = torch.cat(
            [
                frames[:, :1] * (1.0 - TEACHER_PREEMPHASIS_COEFFICIENT),
                frames[:, 1:] - TEACHER_PREEMPHASIS_COEFFICIENT * frames[:, :-1],
            ],
            dim=1,
        )
        real_spec, imag_spec = (frames @ self.windowed_fourier_basis).float().double().chunk(2, dim=1)
        power = real_spec**2 + imag_spec**2
        log_mel = (power @ self.mel_filters).clamp(min=TEACHER_MEL_FLOOR).log().float()
        if log_mel.shape[0] % TEACHER_FRAME_STACK != 0:
            log_mel = F.pad(log_mel, (0, 0, 0, TEACHER_FRAME_STACK - (log_mel.shape[0] % TEACHER_FRAME_STACK)))
        norm_mel = (log_mel - log_mel.mean(0)) / torch.sqrt(
            log_mel.var(0, correction=1).clamp(min=0.0) + TEACHER_NORMALIZATION_EPSILON
        )
        return norm_mel.reshape(1, -1, norm_mel.shape[1] * TEACHER_FRAME_STACK)

    @torch.no_grad()
    def teacher_states(self, input_features: torch.Tensor) -> torch.Tensor:
        proj = self.teacher.feature_projection
        normed = _apply_ln(input_features, proj.layer_norm, torch.bfloat16)
        hidden = proj.projection(normed)
        bsz, n_frames, hidden_size = hidden.shape
        positions = torch.arange(n_frames, device=hidden.device)
        attn = self.teacher.encoder.layers[0].self_attn
        dist = (positions[None, :] - positions[:, None]).clamp(
            -attn.left_max_position_embeddings, attn.right_max_position_embeddings
        ) + attn.left_max_position_embeddings
        for layer in self.teacher.encoder.layers:
            hidden = (
                hidden.float()
                + FEED_FORWARD_RESIDUAL_SCALE
                * layer.ffn1(_apply_ln(hidden, layer.ffn1_layer_norm, torch.bfloat16)).float()
            )
            norm_attn = _apply_ln(hidden, layer.self_attn_layer_norm, torch.bfloat16)
            attn = layer.self_attn
            qkv = F.linear(norm_attn, attn.query_key_value_weight, attn.query_key_value_bias)
            q, k, v = qkv.view(bsz, n_frames, 3, attn.num_heads, attn.head_size).permute(2, 0, 3, 1, 4)
            pos_bias = (q @ attn.distance_embedding.weight.T).float().gather(-1, dist.expand(*q.shape[:2], -1, -1))
            probs = ((q.float() @ k.float().transpose(-1, -2) + pos_bias) * attn.scaling).softmax(dim=-1)
            attn_out = (probs.to(v.dtype) @ v).transpose(1, 2).reshape(bsz, n_frames, hidden_size)
            hidden = hidden + attn.linear_out(attn_out).float()

            conv = layer.conv_module
            norm_conv = _apply_ln(hidden, conv.layer_norm, torch.bfloat16)
            pw1 = F.linear(norm_conv, conv.pointwise_conv1.weight[..., 0])
            vals, gates = pw1.float().chunk(2, dim=-1)
            gated = (vals * torch.sigmoid(gates)).to(pw1.dtype)
            ksize = conv.depthwise_conv.kernel_size[0]
            conv_out = (
                F.conv1d(
                    F.pad(gated.float().transpose(1, 2), (ksize - 1, 0)),
                    conv.depthwise_conv.weight.float(),
                    groups=hidden_size,
                )
                .transpose(1, 2)
                .to(torch.bfloat16)
            )
            act = F.silu(_apply_ln(conv_out, conv.depthwise_layer_norm, torch.bfloat16))
            hidden = hidden + F.linear(act, conv.pointwise_conv2.weight[..., 0]).float()

            hidden = (
                hidden
                + FEED_FORWARD_RESIDUAL_SCALE
                * layer.ffn2(_apply_ln(hidden, layer.ffn2_layer_norm, torch.bfloat16)).float()
            )
            hidden = _apply_ln(hidden, layer.final_layer_norm, torch.float32)
        return hidden

    @torch.no_grad()
    def forward(self, waveform_44k: torch.Tensor, frame_count: int) -> torch.Tensor:
        device = self.mel_filters.device
        tw = self.teacher_waveform(waveform_44k.float().cpu().unsqueeze(0)).to(device)
        fb = self.filterbank_features(tw)
        states = self.teacher_states(fb.to(torch.bfloat16)).transpose(1, 2)
        t_frames = states.shape[-1]
        ratio = t_frames / frame_count
        centers = (torch.arange(frame_count, device=device, dtype=torch.float32) + 0.5) * ratio
        half_w = 0.5 * SEMANTIC_WINDOW_RATIO * ratio
        bounds = torch.stack([centers - half_w, centers + half_w]).clamp(0, t_frames)
        idx = bounds.floor().long()
        prefix = F.pad(states.cumsum(dim=-1), (1, 0))
        integrals = prefix[..., idx] + states[..., idx.clamp(max=t_frames - 1)] * (bounds - idx)
        return (integrals[..., 1, :] - integrals[..., 0, :]) / (bounds[1] - bounds[0]).clamp(min=1e-6)


class _Snake1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.to(x.dtype)
        return x + (1.0 / (alpha + 1e-9)) * torch.sin(alpha * x).pow(2)


class _ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.input_activation = _Snake1d(channels)
        self.dilated_conv = CausalConv1d(channels, channels, 7, dilation=dilation)
        self.output_activation = _Snake1d(channels)
        self.pointwise_conv = CausalConv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dilated_conv(self.input_activation(x))
        h = self.pointwise_conv(self.output_activation(h))
        return x + h


class _EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.residual_units = nn.ModuleList(_ResidualUnit(in_channels, d) for d in RESIDUAL_UNIT_DILATIONS)
        self.activation = _Snake1d(in_channels)
        self.downsample_conv = CausalConv1d(in_channels, out_channels, kernel_size=2 * stride, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for unit in self.residual_units:
            x = unit(x)
        return self.downsample_conv(self.activation(x))


class Zonos3CodecEncoder(nn.Module):
    """Acoustic encoder + semantic encoder + optional w2v-BERT teacher mapping 44.1 kHz audio to ``[F, 10]`` codes."""

    def __init__(self, to_internal_kernel: torch.Tensor) -> None:
        super().__init__()
        self.to_internal_kernel = to_internal_kernel
        self.input_conv = CausalConv1d(1, ENCODER_INPUT_CHANNELS, ENCODER_INPUT_KERNEL_SIZE)
        self.downsample_blocks = nn.ModuleList(
            _EncoderBlock(in_c, out_c, stride) for in_c, out_c, stride in ENCODER_BLOCK_SHAPES
        )
        self.transformer_stages = nn.ModuleList(ProjectedTransformer(spec) for spec in ENCODER_TRANSFORMER_STAGES)
        self.semantic_encoder = nn.Sequential(
            nn.Conv1d(TEACHER_HIDDEN_DIMENSION, SEMANTIC_DIMENSION, 1),
            *(ConvNeXtBlock(SEMANTIC_DIMENSION, CONVNEXT_HIDDEN_DIMENSION) for _ in range(CONVNEXT_DEPTH)),
        )
        self.quantizer = SemanticResidualQuantizer()
        self.teacher: W2vBertSemanticFeatures | None = None

    @classmethod
    def from_artifact(cls, codec_dir: str | Path, device: torch.device | str) -> Zonos3CodecEncoder:
        codec_dir = Path(codec_dir)
        device = torch.device(device)
        encoder_file = codec_dir / ENCODER_FILE
        if not encoder_file.is_file():
            raise FileNotFoundError(f"Expected {encoder_file} in codec directory {codec_dir}")
        state = load_safetensors(str(encoder_file), device=str(device))
        to_internal_kernel = state.pop("to_internal_kernel").cpu()
        with torch.device("meta"):
            encoder = cls(to_internal_kernel)
        encoder.load_state_dict(state, strict=True, assign=True)
        encoder = encoder.eval().requires_grad_(False)
        for quantizer in (encoder.quantizer.semantic_quantizer, *encoder.quantizer.residual_quantizers):
            quantizer.cache_normalized_codebook()
        if (codec_dir / TEACHER_FILE).is_file() and (codec_dir / "config.json").is_file():
            encoder.teacher = W2vBertSemanticFeatures.from_artifact(codec_dir, device=device)
        return encoder

    @torch.no_grad()
    def acoustic_latent(self, internal_waveform: torch.Tensor) -> torch.Tensor:
        x = self.input_conv(internal_waveform[:, None])
        for block in self.downsample_blocks:
            x = block(x)
        x = patch_down(x, WAVEFORM_PATCH_SIZE)
        stage_dtype = self.transformer_stages[0].layers[0].norm1.weight.dtype
        x = x.to(stage_dtype)
        for idx, stage in enumerate(self.transformer_stages):
            x = stage(x)
            if idx < len(self.transformer_stages) - 1:
                x = patch_down(x, STAGE_PATCH_SIZE)
        return x

    @torch.no_grad()
    def encode_with_teacher_features(
        self,
        waveform_44k: torch.Tensor,
        teacher_features: torch.Tensor,
    ) -> torch.Tensor:
        device = self.input_conv.weight.device
        num_frames = audio_frames(waveform_44k.shape[-1])
        padded = F.pad(waveform_44k.float().cpu(), (0, num_frames * SAMPLES_PER_FRAME - waveform_44k.shape[-1]))
        internal = sinc_resample(
            padded.unsqueeze(0),
            self.to_internal_kernel.float(),
            EXTERNAL_RESAMPLE_RATIO,
            INTERNAL_RESAMPLE_RATIO,
        )
        need_samples = num_frames * INTERNAL_SAMPLES_PER_FRAME
        if internal.shape[-1] < need_samples:
            internal = F.pad(internal, (0, need_samples - internal.shape[-1]))
        internal = internal[:, :need_samples].to(device=device, dtype=self.input_conv.weight.dtype)
        latent = self.acoustic_latent(internal)

        sem_in = teacher_features.to(device=device, dtype=self.semantic_encoder[0].weight.dtype)
        sem_h = self.semantic_encoder[0](sem_in)
        sem_h = convnext_stack(self.semantic_encoder[1:], sem_h).transpose(1, 2)
        codes = self.quantizer.encode(latent, sem_h)[0].transpose(0, 1)
        return codes[:num_frames].to(torch.int16)

    @torch.no_grad()
    def encode_waveform(self, waveform_44k: torch.Tensor) -> torch.Tensor:
        """Encode a 44.1 kHz mono waveform ``(samples,)`` into ``int16 [F, 10]`` codec codes."""
        if self.teacher is None:
            raise RuntimeError(
                "w2v-BERT semantic teacher is not loaded; "
                "ensure teacher.safetensors and config.json exist in codec_dir."
            )
        wav = waveform_44k.float().reshape(-1)
        total_frames = audio_frames(wav.shape[-1])
        chunks: list[torch.Tensor] = []
        start_f = 0
        while start_f < total_frames:
            ctx_start = max(0, start_f - LANE_CONTEXT_FRAMES)
            end_f = min(total_frames, ctx_start + LANE_FRAMES)
            lane_f = end_f - ctx_start
            s0 = ctx_start * SAMPLES_PER_FRAME
            s1 = end_f * SAMPLES_PER_FRAME
            seg = wav[s0:s1].cpu()
            if s1 > wav.numel():
                seg = F.pad(seg, (0, s1 - wav.numel()))
            feats = self.teacher(seg, lane_f)
            lane_codes = self.encode_with_teacher_features(seg, feats)
            keep_from = start_f - ctx_start
            chunks.append(lane_codes[keep_from:])
            start_f = end_f
        return torch.cat(chunks) if len(chunks) > 1 else chunks[0]

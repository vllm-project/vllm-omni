# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Building blocks for the Zonos3 ZAC-1 audio codec (portable PyTorch + Triton)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

CONVNEXT_LAYER_NORM_EPSILON = 1e-6
CONVNEXT_KERNEL_SIZE = 7
CODEBOOK_DIMENSION = 8
TRANSFORMER_LAYER_NORM_EPSILON = 1e-5
ROPE_MAX_PERIOD = 10000.0
LOCAL_ATTENTION_BLOCK_FRAMES = 64

ISTFT_HEAD_DEPTH = 8
ISTFT_HEAD_WIDTH = 768
ISTFT_FFT_SIZES = (736, 2208)
ISTFT_HOP_SAMPLES = 184
ISTFT_MIXER_KERNEL_SIZE = 127
MAX_SPECTRAL_MAGNITUDE = 1e2
ISTFT_HEAD_LAYER_NORM_EPSILON = 1e-6
INVERSE_FFT_FRAMES = 1024

CODEC_ATTENTION_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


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


def patch_down(hidden_states: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Fold ``patch_size`` consecutive frames into channels: ``(B, C, T) -> (B, C * p, T / p)``."""
    batch, channels, frames = hidden_states.shape
    patched = hidden_states.reshape(batch, channels, frames // patch_size, patch_size)
    return patched.permute(0, 1, 3, 2).reshape(batch, channels * patch_size, frames // patch_size)


def patch_up(hidden_states: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Unfold channels into ``patch_size`` frames: ``(B, C, T) -> (B, C / p, T * p)``."""
    batch, channels, frames = hidden_states.shape
    patched = hidden_states.reshape(batch, channels // patch_size, patch_size, frames)
    return patched.permute(0, 1, 3, 2).reshape(batch, channels // patch_size, frames * patch_size)


def sinc_resample(
    waveform: torch.Tensor,
    kernel: torch.Tensor,
    input_ratio: int,
    output_ratio: int,
) -> torch.Tensor:
    """Polyphase resample ``(B, samples)`` by ``output_ratio / input_ratio`` with a fixed sinc kernel."""
    batch, sample_count = waveform.shape
    kernel_half_width = (kernel.shape[-1] - input_ratio) // 2
    padded = F.pad(waveform[:, None], (kernel_half_width, kernel_half_width + input_ratio))
    phases = F.conv1d(padded, kernel, stride=input_ratio)
    resampled = phases.transpose(1, 2).reshape(batch, -1)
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

    def __init__(self, channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.dwconv = CausalConv1d(channels, channels, CONVNEXT_KERNEL_SIZE, groups=channels)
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


class FactorizedVectorQuantizer(nn.Module):
    """Low-dimensional cosine-similarity vector quantizer with in/out projections."""

    def __init__(self, input_dimension: int, codebook_size: int) -> None:
        super().__init__()
        self.in_proj = nn.Conv1d(input_dimension, CODEBOOK_DIMENSION, 1)
        self.out_proj = nn.Conv1d(CODEBOOK_DIMENSION, input_dimension, 1)
        self.codebook = nn.Embedding(codebook_size, CODEBOOK_DIMENSION)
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
        return self.out_proj(self.codebook(codes).transpose(1, 2))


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

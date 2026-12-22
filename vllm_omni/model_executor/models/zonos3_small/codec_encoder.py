# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3 ZAC-1 audio codec encoder and w2v-BERT semantic teacher: 44.1 kHz waveform -> 10-codebook 15 fps codes."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from torch import nn

from vllm_omni.model_executor.models.zonos3_small.codec_decoder import (
    CONVNEXT_DEPTH,
    CONVNEXT_HIDDEN_DIMENSION,
    EXTERNAL_RESAMPLE_RATIO,
    EXTERNAL_SAMPLES_PER_FRAME,
    INTERNAL_RESAMPLE_RATIO,
    INTERNAL_SAMPLES_PER_FRAME,
    LARGE_STAGE,
    SEMANTIC_DIMENSION,
    SMALL_STAGE,
    STAGE_PATCH_SIZE,
    SemanticResidualQuantizer,
)
from vllm_omni.model_executor.models.zonos3_small.codec_layers import (
    CausalConv1d,
    ConvNeXtBlock,
    ProjectedTransformer,
    TransformerStageSpec,
    convnext_stack,
    patch_down,
    sinc_resample,
)
from vllm_omni.model_executor.models.zonos3_small.constants import SAMPLE_RATE_HZ

ENCODER_FILE = "codec_encoder.safetensors"
TEACHER_FILE = "teacher.safetensors"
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

ENCODER_TRANSFORMER_STAGES: tuple[TransformerStageSpec, ...] = (
    replace(SMALL_STAGE, input_dimension=5888),
    SMALL_STAGE,
    SMALL_STAGE,
    replace(SMALL_STAGE, output_dimension=640, context_frames=300),
    LARGE_STAGE,
)


def sinc_kernel(
    orig_freq: int,
    new_freq: int,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
) -> torch.Tensor:
    """Build Hann-windowed sinc resampling kernel matching torchaudio / ZAC-1 training."""
    gcd = math.gcd(int(orig_freq), int(new_freq))
    orig = int(orig_freq) // gcd
    new = int(new_freq) // gcd
    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    idx = torch.arange(-width, width + orig, dtype=torch.float64)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype=torch.float64)[:, None, None] / new + idx
    t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    scale = base_freq / orig
    kernels = torch.where(t == 0, torch.ones_like(t), t.sin() / t)
    return (kernels * window * scale).to(torch.float32)


class _TeacherFeedForward(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.intermediate_dense = nn.Linear(hidden_size, intermediate_size)
        self.output_dense = nn.Linear(intermediate_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.output_dense(F.silu(self.intermediate_dense(hidden_states)))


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


class _TeacherConvolutionModule(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_size = int(config["hidden_size"])
        eps = float(config["layer_norm_eps"])
        kernel_size = int(config["conv_depthwise_kernel_size"])
        self.layer_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.pointwise_conv1 = nn.Conv1d(hidden_size, 2 * hidden_size, 1, bias=False)
        self.depthwise_conv = nn.Conv1d(hidden_size, hidden_size, kernel_size, groups=hidden_size, bias=False)
        self.depthwise_layer_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.pointwise_conv2 = nn.Conv1d(hidden_size, hidden_size, 1, bias=False)


class _TeacherLayer(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_size = int(config["hidden_size"])
        eps = float(config["layer_norm_eps"])
        self.ffn1_layer_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.ffn1 = _TeacherFeedForward(hidden_size, int(config["intermediate_size"]))
        self.self_attn_layer_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.self_attn = _TeacherSelfAttention(config)
        self.conv_module = _TeacherConvolutionModule(config)
        self.ffn2_layer_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.ffn2 = _TeacherFeedForward(hidden_size, int(config["intermediate_size"]))
        self.final_layer_norm = nn.LayerNorm(hidden_size, eps=eps)


class _TeacherFeatureProjection(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(int(config["feature_projection_input_dim"]), eps=float(config["layer_norm_eps"]))
        self.projection = nn.Linear(int(config["feature_projection_input_dim"]), int(config["hidden_size"]))


class _TeacherEncoder(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_TeacherLayer(config) for _ in range(int(config["num_hidden_layers"])))


class _Wav2Vec2BertTeacher(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.config = config
        self.feature_projection = _TeacherFeatureProjection(config)
        self.encoder = _TeacherEncoder(config)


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
            positions = torch.arange(n_frames, device=norm_attn.device)
            dist = (positions[None, :] - positions[:, None]).clamp(
                -attn.left_max_position_embeddings, attn.right_max_position_embeddings
            ) + attn.left_max_position_embeddings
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
        encoder = cls(to_internal_kernel)
        encoder.load_state_dict(state, strict=True, assign=True)
        encoder = encoder.eval().requires_grad_(False)
        encoder.quantizer.semantic_quantizer.cache_normalized_codebook()
        for q in encoder.quantizer.residual_quantizers:
            q.cache_normalized_codebook()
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
        num_frames = max(1, math.ceil(waveform_44k.shape[-1] / EXTERNAL_SAMPLES_PER_FRAME))
        padded = F.pad(
            waveform_44k.float().cpu(), (0, num_frames * EXTERNAL_SAMPLES_PER_FRAME - waveform_44k.shape[-1])
        )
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
        sem_codes, sem_q = self.quantizer.semantic_quantizer.encode(sem_h.float())
        sem_pred_in = convnext_stack(self.quantizer.semantic_head[:-1], sem_q).transpose(1, 2)
        sem_pred = self.quantizer.semantic_head[-1](sem_pred_in.to(self.quantizer.semantic_head[-1].weight.dtype))
        res_codes = self.quantizer.encode_residual(latent.float(), sem_pred.float())
        codes = torch.cat((sem_codes.unsqueeze(1), res_codes), dim=1)[0].transpose(0, 1)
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
        total_frames = max(1, math.ceil(wav.shape[-1] / EXTERNAL_SAMPLES_PER_FRAME))
        if total_frames <= LANE_FRAMES:
            padded = F.pad(wav.cpu(), (0, total_frames * EXTERNAL_SAMPLES_PER_FRAME - wav.shape[-1]))
            feats = self.teacher(padded, total_frames)
            return self.encode_with_teacher_features(padded, feats)

        chunks: list[torch.Tensor] = []
        start_f = 0
        while start_f < total_frames:
            ctx_start = max(0, start_f - LANE_CONTEXT_FRAMES)
            end_f = min(total_frames, ctx_start + LANE_FRAMES)
            lane_f = end_f - ctx_start
            s0 = ctx_start * EXTERNAL_SAMPLES_PER_FRAME
            s1 = end_f * EXTERNAL_SAMPLES_PER_FRAME
            seg = wav[s0:s1].cpu()
            if seg.shape[-1] < lane_f * EXTERNAL_SAMPLES_PER_FRAME:
                seg = F.pad(seg, (0, lane_f * EXTERNAL_SAMPLES_PER_FRAME - seg.shape[-1]))
            feats = self.teacher(seg, lane_f)
            lane_codes = self.encode_with_teacher_features(seg, feats)
            keep_from = start_f - ctx_start
            chunks.append(lane_codes[keep_from:])
            start_f = end_f
        return torch.cat(chunks, dim=0)[:total_frames]


def resample_to_44k(waveform: torch.Tensor, orig_sr: int) -> torch.Tensor:
    """Resample 1D float32 mono waveform to 44.1 kHz using ``soxr``."""
    if orig_sr == SAMPLE_RATE_HZ:
        return waveform.float()
    import soxr

    resampled = soxr.resample(waveform.detach().cpu().float().numpy(), orig_sr, SAMPLE_RATE_HZ)
    return torch.from_numpy(resampled).float()

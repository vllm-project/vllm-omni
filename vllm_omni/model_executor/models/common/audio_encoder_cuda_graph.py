# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reusable bucketed CUDA Graph runners for voice-clone audio encoders.

Provides composable GPU-resident building blocks shared across TTS/Omni models:
- GPU Conv1d-STFT log-mel front end (no cuFFT plan allocation, graph-capturable).
- Exact-length bucketed ``ECAPATimeDelayNet`` forward & standalone CUDA Graph
  runner (shared by Qwen3-TTS, Confucius4-TTS, Qwen2.5-Omni).
- Exact-length strided-conv tail masking for causal ``MimiConv1d`` reference
  encoders (shared by Qwen3-TTS, Breeze-TTS-2, PersonaPlex).
- ``JointMimiECAPACudaGraphRunner``: captures Mimi reference encoding and
  GPU-Mel + ECAPA speaker encoding concurrently inside a single multi-stream
  event fork-join CUDA Graph, hiding speaker-encoder latency behind Mimi and
  sharing one graph memory pool across all buckets and standalone x-vector
  replays.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform
from vllm_omni.utils.audio import mel_filter_bank

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.common.ecapa_tdnn import ECAPATimeDelayNet

logger = init_logger(__name__)

DEFAULT_AUDIO_ENCODER_BUCKET_FRAMES: tuple[int, ...] = (32, 48, 64, 96, 128, 192, 256)
MEL_N_FFT = 1024
MEL_HOP = 256
MEL_REFLECT_PAD = (MEL_N_FFT - MEL_HOP) // 2
MEL_FMIN = 0
MEL_FMAX = 12000
MEL_CLIP = 1e-5


def build_dft_conv_weight(n_fft: int, device: torch.device) -> torch.Tensor:
    """Precompute Hann-windowed real+imag DFT basis as Conv1d weights ``[2*(n_fft//2+1), 1, n_fft]``."""
    n = torch.arange(n_fft, dtype=torch.float64)
    k = torch.arange(n_fft // 2 + 1, dtype=torch.float64)[:, None]
    window = torch.hann_window(n_fft, dtype=torch.float64)
    angle = 2.0 * math.pi * k * n[None, :] / n_fft
    real_w = torch.cos(angle) * window[None, :]
    imag_w = -torch.sin(angle) * window[None, :]
    return torch.cat([real_w, imag_w], dim=0).unsqueeze(1).to(device=device, dtype=torch.float32).contiguous()


def reflect_index(length: torch.Tensor, width: int, pad: int) -> torch.Tensor:
    """Gather indices for reflect-padding ``pad`` steps around the first ``length`` positions."""
    pos = torch.arange(-pad, width + pad, device=length.device)
    idx = pos.abs()
    over = idx - (length - 1)
    idx = torch.where(over > 0, (length - 1) - over, idx)
    return idx.clamp(0, width - 1)


def gpu_log_mel_from_static_wav(
    wav_1d: torch.Tensor,
    clip_samples: torch.Tensor,
    dft_weight: torch.Tensor,
    mel_basis: torch.Tensor,
    *,
    n_fft: int = MEL_N_FFT,
    hop_size: int = MEL_HOP,
    clip_val: float = MEL_CLIP,
) -> torch.Tensor:
    """Compute exact-length log-mel ``[1, n_mels, mel_width]`` via Conv1d-STFT on a static waveform buffer."""
    mel_width = wav_1d.shape[0] // hop_size
    pad = (n_fft - hop_size) // 2
    out_len = (mel_width - 1) * hop_size + n_fft
    pos = torch.arange(-pad, out_len - pad, device=wav_1d.device)
    idx = pos.abs()
    over = idx - (clip_samples - 1)
    idx = torch.where(over > 0, (clip_samples - 1) - over, idx)
    idx = idx.clamp(0, wav_1d.shape[0] - 1)
    padded = wav_1d.index_select(0, idx).view(1, 1, out_len)
    stft_ri = F.conv1d(padded, dft_weight, stride=hop_size)
    n_bins = n_fft // 2 + 1
    real = stft_ri[:, :n_bins, :]
    imag = stft_ri[:, n_bins:, :]
    mag = torch.sqrt(real * real + imag * imag + 1e-9)
    mel = torch.matmul(mel_basis, mag)
    return torch.log(torch.clamp(mel, min=clip_val))


def _time_delay_block(block: nn.Module, x: torch.Tensor, indices: dict[int, torch.Tensor]) -> torch.Tensor:
    conv = block.conv
    pad = int(conv.dilation[0]) * (int(conv.kernel_size[0]) - 1) // 2
    if pad:
        x = x.index_select(2, indices[pad])
    return F.relu(F.conv1d(x, conv.weight, conv.bias, dilation=conv.dilation))


def ecapa_conv_pads(speaker_encoder: nn.Module) -> frozenset[int]:
    """Return unique non-zero symmetric reflect-pad widths across ``Conv1d`` layers."""
    return frozenset(
        int(m.dilation[0]) * (int(m.kernel_size[0]) - 1) // 2
        for m in speaker_encoder.modules()
        if isinstance(m, nn.Conv1d)
    ) - {0}


def encode_ecapa_bucketed(
    speaker_encoder: ECAPATimeDelayNet,
    wav_1d: torch.Tensor,
    clip_samples: torch.Tensor,
    mel_frames: torch.Tensor,
    *,
    dft_weight: torch.Tensor,
    mel_basis: torch.Tensor,
    ecapa_pads: frozenset[int],
    spk_dtype: torch.dtype,
    n_fft: int = MEL_N_FFT,
    hop_size: int = MEL_HOP,
) -> torch.Tensor:
    """Exact-length ECAPA-TDNN embedding from a static bucketed waveform buffer."""
    mel_width = wav_1d.shape[0] // hop_size
    mels = gpu_log_mel_from_static_wav(
        wav_1d,
        clip_samples,
        dft_weight,
        mel_basis,
        n_fft=n_fft,
        hop_size=hop_size,
    ).to(spk_dtype)
    indices = {pad: reflect_index(mel_frames, mel_width, pad) for pad in ecapa_pads}
    mask = (torch.arange(mel_width, device=mels.device) < mel_frames).to(spk_dtype)[None, None]
    x = _time_delay_block(speaker_encoder.blocks[0], mels, indices)
    outputs = []
    for layer in speaker_encoder.blocks[1:]:
        residual = x
        x = _time_delay_block(layer.tdnn1, x, indices)
        first, *rest = torch.chunk(x, layer.res2net_block.scale, dim=1)
        parts = [first]
        for block, part in zip(layer.res2net_block.blocks, rest):
            if len(parts) > 1:
                part = part + parts[-1]
            parts.append(_time_delay_block(block, part, indices))
        x = _time_delay_block(layer.tdnn2, torch.cat(parts, dim=1), indices)
        se = layer.se_block
        mean = ((x * mask).sum(2, keepdim=True, dtype=torch.float32) / mel_frames).to(x.dtype)
        x = x * torch.sigmoid(se.conv2(F.relu(se.conv1(mean)))) + residual
        outputs.append(x)
    x = _time_delay_block(speaker_encoder.mfa, torch.cat(outputs, dim=1), indices)
    asp = speaker_encoder.asp
    mean, std = asp._compute_statistics(x, mask / mel_frames.to(x.dtype))
    attention = torch.cat(
        [
            x,
            mean.unsqueeze(2).expand(-1, -1, mel_width),
            std.unsqueeze(2).expand(-1, -1, mel_width),
        ],
        dim=1,
    )
    attention = asp.conv(torch.tanh(_time_delay_block(asp.tdnn, attention, indices)))
    attention = F.softmax(attention.masked_fill(mask == 0, float("-inf")), dim=2)
    mean, std = asp._compute_statistics(x, attention)
    return speaker_encoder.fc(torch.cat((mean, std), dim=1).unsqueeze(2)).squeeze(-1)[0]


def _pad_tail_hook(
    clip_samples: torch.Tensor,
    samples_per_step: int,
    conv: nn.Module,
    inputs: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    hs = inputs[0]
    clip_steps = (clip_samples + samples_per_step - 1) // samples_per_step
    inside = torch.arange(hs.shape[-1], device=hs.device) < clip_steps
    if getattr(conv, "pad_mode", "constant") == "replicate":
        tail = hs.index_select(-1, (clip_steps - 1).view(1))
    else:
        tail = 0.0
    return (torch.where(inside, hs, tail), *inputs[1:])


_SUPPORTED_MIMI_PAD_MODES = ("constant", "replicate")


@contextlib.contextmanager
def exact_length_mimi(mimi_encoder: nn.Module, clip_samples: torch.Tensor) -> Iterator[None]:
    """Mask padded tails past ``clip_samples`` before every strided causal ``MimiConv1d``."""
    from transformers.models.mimi.modeling_mimi import MimiConv1d

    handles = []
    samples_per_step = 1
    try:
        for mod in mimi_encoder.modules():
            if not isinstance(mod, MimiConv1d):
                continue
            if not getattr(mod, "causal", False):
                raise ValueError("exact_length_mimi requires all MimiConv1d layers to be causal")
            pad_mode = getattr(mod, "pad_mode", "constant")
            if pad_mode not in _SUPPORTED_MIMI_PAD_MODES:
                raise ValueError(
                    f"exact_length_mimi only supports pad_mode in {_SUPPORTED_MIMI_PAD_MODES}, got {pad_mode!r}"
                )
            if int(mod.conv.stride[0]) > 1:
                handles.append(
                    mod.register_forward_pre_hook(functools.partial(_pad_tail_hook, clip_samples, samples_per_step))
                )
                samples_per_step *= int(mod.conv.stride[0])
        yield
    finally:
        for handle in handles:
            handle.remove()


@dataclass
class _CapturedSpeakerBucket:
    graph: torch.cuda.CUDAGraph
    static_wav: torch.Tensor
    static_speaker: torch.Tensor


@dataclass
class _CapturedJointBucket:
    graph: torch.cuda.CUDAGraph
    static_wav: torch.Tensor
    static_codes: torch.Tensor
    static_speaker: torch.Tensor


class ECAPASpeakerEncoderCudaGraphRunner:
    """Standalone bucketed CUDA Graph runner for ``ECAPATimeDelayNet`` + GPU Conv1d-STFT mel."""

    def __init__(
        self,
        speaker_encoder: ECAPATimeDelayNet,
        *,
        sample_rate: int = 24000,
        codec_hop: int = 1920,
        bucket_frames: Iterable[int] = DEFAULT_AUDIO_ENCODER_BUCKET_FRAMES,
    ) -> None:
        self.speaker_encoder = speaker_encoder
        self.sample_rate = int(sample_rate)
        self.codec_hop = int(codec_hop)
        self.bucket_frames = tuple(sorted({int(f) for f in bucket_frames if int(f) > 0}))

        spk_param = next(speaker_encoder.parameters())
        self.device = spk_param.device
        self.spk_dtype = spk_param.dtype
        num_mels = int(speaker_encoder.blocks[0].conv.in_channels)
        self._dft_weight = build_dft_conv_weight(MEL_N_FFT, self.device)
        self._mel_basis = (
            mel_filter_bank(
                sr=self.sample_rate,
                n_fft=MEL_N_FFT,
                n_mels=num_mels,
                fmin=MEL_FMIN,
                fmax=MEL_FMAX,
            )
            .to(device=self.device, dtype=torch.float32)
            .contiguous()
        )
        self._ecapa_pads = ecapa_conv_pads(speaker_encoder)
        self._min_mel_frames = max(self._ecapa_pads, default=0) + 1
        self._clip_samples = torch.zeros((), dtype=torch.long, device=self.device)
        self._mel_frames = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._speaker_graphs: dict[int, _CapturedSpeakerBucket] = {}
        self._pool = None

    @property
    def enabled(self) -> bool:
        return bool(self._speaker_graphs)

    def _encode_ecapa(
        self,
        wav_1d: torch.Tensor,
        clip_samples: torch.Tensor,
        mel_frames: torch.Tensor,
    ) -> torch.Tensor:
        return encode_ecapa_bucketed(
            self.speaker_encoder,
            wav_1d,
            clip_samples,
            mel_frames,
            dft_weight=self._dft_weight,
            mel_basis=self._mel_basis,
            ecapa_pads=self._ecapa_pads,
            spk_dtype=self.spk_dtype,
        )

    def capture(self) -> None:
        if not current_omni_platform.is_cuda() or self.device.type != "cuda" or not self.bucket_frames:
            return
        try:
            with torch.get_device_module(self.device).device(self.device):
                pool = torch.cuda.graph_pool_handle()
                stream = torch.cuda.Stream(device=self.device)
                graphs: dict[int, _CapturedSpeakerBucket] = {}
                cudnn_ctx = torch.backends.cudnn.flags(
                    enabled=torch.backends.cudnn.enabled,
                    benchmark=True,
                    benchmark_limit=10,
                    deterministic=torch.backends.cudnn.deterministic,
                    allow_tf32=torch.backends.cudnn.allow_tf32,
                )
                with cudnn_ctx, torch.inference_mode():
                    for frames in reversed(self.bucket_frames):
                        bucket_samples = frames * self.codec_hop
                        static_wav = torch.zeros(bucket_samples, dtype=torch.float32, device=self.device)
                        self._clip_samples.fill_(bucket_samples)
                        self._mel_frames.fill_(bucket_samples // MEL_HOP)
                        stream.wait_stream(torch.cuda.current_stream(self.device))
                        with torch.cuda.stream(stream):
                            for _ in range(2):
                                _ = self._encode_ecapa(static_wav, self._clip_samples, self._mel_frames)
                        torch.accelerator.synchronize(self.device)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=pool, stream=stream):
                            static_spk = self._encode_ecapa(static_wav, self._clip_samples, self._mel_frames)
                        torch.accelerator.synchronize(self.device)
                        graphs[frames] = _CapturedSpeakerBucket(
                            graph=g, static_wav=static_wav, static_speaker=static_spk
                        )
            self._pool = pool
            self._speaker_graphs = {f: graphs[f] for f in self.bucket_frames}
        except RuntimeError:
            self._speaker_graphs.clear()
            logger.warning("ECAPA speaker encoder CUDA Graph capture failed; falling back to eager.", exc_info=True)

    def _select_bucket(self, samples: int) -> tuple[int, int, int] | None:
        if not self._speaker_graphs or samples <= MEL_REFLECT_PAD:
            return None
        mel_frames = samples // MEL_HOP
        if mel_frames < self._min_mel_frames:
            return None
        codec_frames = (samples + self.codec_hop - 1) // self.codec_hop
        for bucket in self.bucket_frames:
            if bucket >= codec_frames:
                return bucket, codec_frames, mel_frames
        return None

    def can_encode(self, samples: int) -> bool:
        """Return whether ``samples`` fits a captured bucket."""
        return self._select_bucket(samples) is not None

    @staticmethod
    def _stage_waveform(wav_24k: np.ndarray, static_wav: torch.Tensor) -> int:
        wav_f32 = np.ascontiguousarray(wav_24k, dtype=np.float32).reshape(-1)
        n = int(wav_f32.size)
        # Blocking copy from pageable CPU buffer completes the host read before
        # returning, preventing races when multiple requests encode back-to-back.
        static_wav[:n].copy_(torch.from_numpy(wav_f32), non_blocking=False)
        return n

    @torch.inference_mode()
    def encode_speaker(self, wav_24k: np.ndarray) -> torch.Tensor | None:
        """Encode 24 kHz mono waveform into ``speaker_embed [enc_dim]``."""
        sel = self._select_bucket(int(wav_24k.size))
        if sel is None:
            return None
        bucket, _codec_frames, mel_frames = sel
        cap = self._speaker_graphs.get(bucket)
        if cap is None:
            return None
        with torch.get_device_module(self.device).device(self.device):
            n = self._stage_waveform(wav_24k, cap.static_wav)
            self._clip_samples.fill_(n)
            self._mel_frames.fill_(mel_frames)
            cap.graph.replay()
            return cap.static_speaker.clone()


class JointMimiECAPACudaGraphRunner(ECAPASpeakerEncoderCudaGraphRunner):
    """Joint Fork-Join CUDA Graph runner for Mimi reference encoder || ECAPA speaker encoder.

    - ``encode_joint(wav_24k)``: single H2D copy + single multi-stream event
      fork-join CUDA Graph returning ``(ref_codes [frames, Q] long, speaker_embed [enc_dim])``.
    - ``encode_speaker(wav_24k)``: standalone ECAPA speaker graph sharing the
      same graph memory pool for x-vector-only requests.
    """

    def __init__(
        self,
        mimi_encoder: nn.Module,
        speaker_encoder: ECAPATimeDelayNet,
        *,
        sample_rate: int = 24000,
        codec_hop: int = 1920,
        num_quantizers: int = 16,
        bucket_frames: Iterable[int] = DEFAULT_AUDIO_ENCODER_BUCKET_FRAMES,
    ) -> None:
        super().__init__(
            speaker_encoder,
            sample_rate=sample_rate,
            codec_hop=codec_hop,
            bucket_frames=bucket_frames,
        )
        self.mimi_encoder = mimi_encoder
        self.num_quantizers = int(num_quantizers)
        self.mimi_dtype = next(mimi_encoder.parameters()).dtype
        self._joint_graphs: dict[int, _CapturedJointBucket] = {}

        from transformers.models.mimi.modeling_mimi import MimiEuclideanCodebook

        for mod in mimi_encoder.modules():
            if isinstance(mod, MimiEuclideanCodebook):
                _ = mod.embed

    @property
    def enabled(self) -> bool:
        return bool(self._joint_graphs)

    def _encode_mimi(self, wav_1d: torch.Tensor) -> torch.Tensor:
        return self.mimi_encoder.encode(
            input_values=wav_1d.to(self.mimi_dtype).view(1, 1, -1),
            num_quantizers=self.num_quantizers,
            return_dict=True,
        ).audio_codes

    def capture(self) -> None:
        if not current_omni_platform.is_cuda() or self.device.type != "cuda" or not self.bucket_frames:
            return
        try:
            self._capture_joint()
        except (RuntimeError, ValueError):
            self._joint_graphs.clear()
            self._speaker_graphs.clear()
            logger.warning(
                "Joint Mimi+ECAPA encoder CUDA Graph capture failed; falling back to eager.",
                exc_info=True,
            )

    def _capture_joint(self) -> None:
        with torch.get_device_module(self.device).device(self.device):
            pool = torch.cuda.graph_pool_handle()
            main_stream = torch.cuda.Stream(device=self.device)
            aux_stream = torch.cuda.Stream(device=self.device)
            joint_graphs: dict[int, _CapturedJointBucket] = {}
            speaker_graphs: dict[int, _CapturedSpeakerBucket] = {}

            cudnn_ctx = torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=True,
                benchmark_limit=10,
                deterministic=torch.backends.cudnn.deterministic,
                allow_tf32=torch.backends.cudnn.allow_tf32,
            )
            with (
                cudnn_ctx,
                exact_length_mimi(self.mimi_encoder, self._clip_samples),
                torch.inference_mode(),
            ):
                # Capture largest bucket first so the shared graph pool is sized once.
                for frames in reversed(self.bucket_frames):
                    bucket_samples = frames * self.codec_hop
                    static_wav = torch.zeros(bucket_samples, dtype=torch.float32, device=self.device)
                    self._clip_samples.fill_(bucket_samples)
                    self._mel_frames.fill_(bucket_samples // MEL_HOP)

                    main_stream.wait_stream(torch.cuda.current_stream(self.device))
                    aux_stream.wait_stream(torch.cuda.current_stream(self.device))
                    for _ in range(2):
                        with torch.cuda.stream(main_stream):
                            ev0 = torch.cuda.Event()
                            ev0.record(main_stream)
                            _ = self._encode_mimi(static_wav)
                        with torch.cuda.stream(aux_stream):
                            aux_stream.wait_event(ev0)
                            _ = self._encode_ecapa(static_wav, self._clip_samples, self._mel_frames)
                            ev1 = torch.cuda.Event()
                            ev1.record(aux_stream)
                        main_stream.wait_event(ev1)
                    torch.accelerator.synchronize(self.device)

                    joint_g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(joint_g, pool=pool, stream=main_stream):
                        ev0 = torch.cuda.Event()
                        ev0.record(main_stream)
                        aux_stream.wait_event(ev0)
                        static_codes = self._encode_mimi(static_wav)
                        with torch.cuda.stream(aux_stream):
                            static_spk = self._encode_ecapa(static_wav, self._clip_samples, self._mel_frames)
                            ev1 = torch.cuda.Event()
                            ev1.record(aux_stream)
                        main_stream.wait_event(ev1)
                    torch.accelerator.synchronize(self.device)

                    spk_g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(spk_g, pool=pool, stream=main_stream):
                        static_spk_only = self._encode_ecapa(static_wav, self._clip_samples, self._mel_frames)
                    torch.accelerator.synchronize(self.device)

                    joint_graphs[frames] = _CapturedJointBucket(
                        graph=joint_g,
                        static_wav=static_wav,
                        static_codes=static_codes,
                        static_speaker=static_spk,
                    )
                    speaker_graphs[frames] = _CapturedSpeakerBucket(
                        graph=spk_g,
                        static_wav=static_wav,
                        static_speaker=static_spk_only,
                    )

        self._pool = pool
        self._joint_graphs = {f: joint_graphs[f] for f in self.bucket_frames}
        self._speaker_graphs = {f: speaker_graphs[f] for f in self.bucket_frames}
        logger.info(
            "Joint Mimi+ECAPA encoder CUDA Graphs captured for buckets %s",
            list(self.bucket_frames),
        )

    @torch.inference_mode()
    def encode_joint(self, wav_24k: np.ndarray) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Encode 24 kHz mono waveform into ``(ref_codes [frames, Q] long, speaker_embed [enc_dim])``."""
        sel = self._select_bucket(int(wav_24k.size))
        if sel is None:
            return None
        bucket, codec_frames, mel_frames = sel
        cap = self._joint_graphs.get(bucket)
        if cap is None:
            return None
        with torch.get_device_module(self.device).device(self.device):
            n = self._stage_waveform(wav_24k, cap.static_wav)
            self._clip_samples.fill_(n)
            self._mel_frames.fill_(mel_frames)
            cap.graph.replay()
            codes = (
                cap.static_codes[0, : self.num_quantizers, :codec_frames]
                .transpose(0, 1)
                .contiguous()
                .to(dtype=torch.long, copy=True)
            )
            speaker = cap.static_speaker.clone()
            return codes, speaker

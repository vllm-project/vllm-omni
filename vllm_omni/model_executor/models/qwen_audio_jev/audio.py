# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audio frontend, encoder and adaptor for Qwen-Audio-3.1-Jev-Tiny.

The encoder and adaptor mirror the released Qwen-Audio-Jev modeling code
(Copyright (c) 2026 Qwen-Audio-Jev Contributors, MIT License) and its adapted
Megatron audio encoder/adaptor (Copyright (c) 2024 NVIDIA CORPORATION,
BSD-style license; see NOTICE and the checkpoint's LICENSE_MEGATRON.txt): two
strided convolutions followed by Qwen3 decoder blocks whose attention is
bidirectional inside each causal block, then a projection-only adaptor that
concatenates four encoder frames per language token.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import WhisperFeatureExtractor
from transformers.audio_utils import mel_filter_bank
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 128


class JevMelFrontend:
    """Unpadded Whisper log-mel features over a 16 kHz mono waveform.

    Features are extracted per recording before any padding, matching the
    checkpoint's ``JevAudioFeatureExtractor``. The returned tensor is shaped
    ``[frames, 128]`` where ``frames == len(waveform) // hop_length``.
    """

    def __init__(self) -> None:
        self._extractor: WhisperFeatureExtractor | None = None

    def _get_extractor(self) -> WhisperFeatureExtractor:
        if self._extractor is None:
            extractor = WhisperFeatureExtractor(
                feature_size=N_MELS,
                sampling_rate=SAMPLE_RATE,
                padding_value=0.0,
                return_attention_mask=True,
            )
            extractor.mel_filters = mel_filter_bank(
                num_frequency_bins=N_FFT // 2 + 1,
                num_mel_filters=N_MELS,
                min_frequency=0.0,
                max_frequency=SAMPLE_RATE / 2,
                sampling_rate=SAMPLE_RATE,
                mel_scale="slaney",
                norm="slaney",
                dtype="float32",
            )
            self._extractor = extractor
        return self._extractor

    def __call__(self, waveform: np.ndarray) -> torch.Tensor:
        audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if audio.size <= N_FFT // 2:
            raise ValueError("Expected a mono recording with more than 200 samples at 16 kHz")
        if not np.isfinite(audio).all():
            raise ValueError("Audio samples must be finite")
        extractor = self._get_extractor()
        features = extractor(
            audio,
            sampling_rate=SAMPLE_RATE,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            return_tensors="np",
        ).input_features[0]
        return torch.from_numpy(np.ascontiguousarray(features.T)).to(torch.float32)


def audio_token_count(frames: int, *, window_size: int = 6000, downsample_rate: int = 16) -> int:
    """Number of language tokens produced for ``frames`` mel frames.

    The adaptor concatenates ``downsample_rate`` encoder frames (16 for Tiny)
    into one language token, and the encoder processes ``window_size`` mel
    frames independently, so windows are counted separately.
    """
    if window_size <= 0 or downsample_rate <= 0:
        raise ValueError(f"window_size and downsample_rate must be positive; got {window_size}, {downsample_rate}")
    windows, tail = divmod(int(frames), int(window_size))
    stride = (window_size + downsample_rate - 1) // downsample_rate
    return windows * stride + (tail + downsample_rate - 1) // downsample_rate


def audio_downsample_rate(audio_config: Mapping[str, Any]) -> int:
    """Mel frames per language token for a Jev audio config."""
    adaptor_rate = int(audio_config["adaptor_downsample_rate"])
    return 4 * adaptor_rate


class _Conv1d(nn.Module):
    def __init__(self, input_size: int, output_size: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(input_size, output_size, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class JevTinyAudioEncoder(nn.Module):
    """Convolutional stack followed by block-causal Qwen3 encoder blocks."""

    def __init__(self, audio_config: Mapping[str, Any]) -> None:
        super().__init__()
        size = int(audio_config["encoder_dim"])
        self.block_size = int(audio_config["block_causal_size"])
        self.conv1 = _Conv1d(int(audio_config["input_size"]), int(audio_config["conv_dim"]))
        self.conv2 = _Conv1d(int(audio_config["conv_dim"]), size)
        encoder_config = Qwen3Config(
            hidden_size=size,
            intermediate_size=int(audio_config["intermediate_size"]),
            num_hidden_layers=int(audio_config["num_blocks"]),
            num_attention_heads=int(audio_config["attention_heads"]),
            num_key_value_heads=int(audio_config["kv_heads"]),
            head_dim=int(audio_config["head_dim"]),
            rms_norm_eps=float(audio_config["rms_norm_eps"]),
            use_cache=False,
            rope_parameters={"rope_type": "default", "rope_theta": float(audio_config["rope_theta"])},
        )
        encoder_config._attn_implementation = "sdpa"
        self.rotary_emb = Qwen3RotaryEmbedding(encoder_config)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(encoder_config, i) for i in range(encoder_config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(size, eps=encoder_config.rms_norm_eps)

    def forward(self, speech: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``[batch, frames, mel_bins]`` features into ``[batch, frames // 4, size]``."""
        x = F.gelu(self.conv1(speech.transpose(1, 2)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        lengths = ((lengths + 1) // 2 + 1) // 2
        positions = torch.arange(x.shape[1], device=x.device)
        valid = positions[None, :] < lengths[:, None]
        blocks = positions // self.block_size
        attention_mask = valid[:, None, None, :] & (blocks[None, :] <= blocks[:, None])
        position_embeddings = self.rotary_emb(x, positions[None, :])
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask, position_embeddings=position_embeddings)
        return self.norm(x).masked_fill(~valid[..., None], 0), lengths


class JevAudioAdaptor(nn.Module):
    """Concatenate ``adaptor_downsample_rate`` encoder frames and project to the LM width."""

    def __init__(self, audio_config: Mapping[str, Any], hidden_size: int) -> None:
        super().__init__()
        self.downsample_rate = int(audio_config["adaptor_downsample_rate"])
        encoder_dim = int(audio_config["encoder_dim"])
        ffn_dim = int(audio_config["adaptor_ffn_dim"])
        self.linear1 = nn.Linear(encoder_dim * self.downsample_rate, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, hidden_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time, size = x.shape
        rate = self.downsample_rate
        chunks = (time + rate - 1) // rate
        x = F.pad(x, (0, 0, 0, chunks * rate - time)).reshape(batch, chunks, size * rate)
        x = self.linear2(F.relu(self.linear1(x)))
        lengths = (lengths + rate - 1) // rate
        return x, lengths


__all__ = [
    "HOP_LENGTH",
    "JevAudioAdaptor",
    "JevMelFrontend",
    "JevTinyAudioEncoder",
    "N_FFT",
    "N_MELS",
    "SAMPLE_RATE",
    "audio_downsample_rate",
    "audio_token_count",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Left-8 audio tower. Parameter names follow inclusionAI/LLaDA3.0-Live (Apache-2.0)."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import WhisperFeatureExtractor

SAMPLES = 6400
STEPS = 5
HISTORY = 8


def extract_mel(extractor: WhisperFeatureExtractor, samples: np.ndarray) -> torch.Tensor:
    wave = np.asarray(samples, dtype=np.float32)
    if wave.shape != (SAMPLES,) or not np.isfinite(wave).all():
        raise ValueError("Expected 6400 finite mono samples at 16 kHz")
    mel = extractor(wave, sampling_rate=16000, padding=False, truncation=False, return_tensors="pt").input_features
    if mel.shape != (1, extractor.feature_size, 40):
        raise ValueError("Expected 40 mel frames per chunk")
    return mel[0]


class AudioAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def project(layer):
            return layer(x).unflatten(-1, (self.heads, -1)).transpose(0, 1).unsqueeze(0)

        out = F.scaled_dot_product_attention(project(self.q_proj), project(self.k_proj), project(self.v_proj))
        return self.out_proj(out.squeeze(0).transpose(0, 1).flatten(1))


class AudioLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(cfg.d_model)
        self.self_attn = AudioAttention(cfg.d_model, cfg.encoder_attention_heads)
        self.final_layer_norm = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.encoder_ffn_dim)
        self.fc2 = nn.Linear(cfg.encoder_ffn_dim, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class AudioEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        channels = cfg.downsample_hidden_size
        self.num_mel_bins = cfg.num_mel_bins
        self.graphs = None
        self.padded_frames = 2 * cfg.n_window
        self.conv1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.conv_out = nn.Linear(channels * math.ceil(cfg.num_mel_bins / 8), cfg.d_model, bias=False)
        self.layers = nn.ModuleList(AudioLayer(cfg) for _ in range(cfg.encoder_layers))
        self.layer_norm = nn.LayerNorm(cfg.d_model)

    def _cnn(self, mel: torch.Tensor) -> torch.Tensor:
        # Padding before the strided CNN matters even for the last valid step.
        x = F.pad(mel.to(self.conv1.weight), (0, self.padded_frames - 40))[:, None]
        for conv in (self.conv1, self.conv2, self.conv3):
            x = F.gelu(conv(x))
        x = self.conv_out(x.permute(0, 3, 1, 2).flatten(2))[:, :STEPS]
        half = x.shape[-1] // 2
        freq = torch.arange(half, device=x.device, dtype=torch.float32) * (-math.log(10000) / (half - 1))
        angles = torch.arange(STEPS, device=x.device)[:, None] * freq.exp()
        # Positions restart in each chunk. Bidirectional attention sees all
        # five steps of each chunk, but only the current five leave the tower.
        window = (x + torch.cat((angles.sin(), angles.cos()), dim=-1).to(x.dtype)).flatten(0, 1)
        return window

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        if self.graphs is not None:
            mel = mel.to(self.conv1.weight.device)
            if self.graphs.can_replay(mel):
                return self.graphs.run(mel)
        return self.encode(mel)

    def encode(self, mel):
        # Keep the reference CNN batch shape across window sizes.
        window = torch.cat([self._cnn(item) for item in mel.split(1)])
        for layer in self.layers:
            window = layer(window)
        return self.layer_norm(window)[-STEPS:]


class AudioProjector(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.adapter_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.adapter_hidden_dim, cfg.adapter_output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(x)

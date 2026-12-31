# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Feature and frame-stack geometry for the released Hy-SimulMT tower."""

from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import WhisperFeatureExtractor


def audio_token_count(mel_frames: int, config: Mapping[str, int]) -> int:
    chunk_size = 2 * config["n_window"]
    chunks, tail = divmod(mel_frames, chunk_size)
    encoder_frames = chunks * ((chunk_size + 7) // 8) + (tail + 7) // 8
    stack_size = config["fsk_size"]
    return (encoder_frames + stack_size - 1) // stack_size


def extract_mel(
    waveform: np.ndarray, sample_rate: int, max_samples: int, extractor: WhisperFeatureExtractor
) -> torch.Tensor:
    if not 0 < len(waveform) <= max_samples:
        raise ValueError(f"Hy-SimulMT requires nonempty audio of at most {max_samples / sample_rate:g} seconds")
    samples = len(waveform)
    min_samples = extractor.n_fft // 2 + 1
    if samples < min_samples:
        waveform = np.pad(waveform, (0, min_samples - samples))
    features = extractor(
        waveform,
        sampling_rate=sample_rate,
        padding="longest",
        pad_to_multiple_of=extractor.hop_length,
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    frames = min(int(features.attention_mask.sum()), (samples + extractor.hop_length - 1) // extractor.hop_length)
    return features.input_features[0, :, :frames].contiguous()


class FrameStackAdapter(nn.Module):
    def __init__(self, encoder_dim: int, llm_dim: int, stack_size: int) -> None:
        super().__init__()
        self.stack_size = stack_size
        self.layers = nn.Sequential(
            nn.Linear(encoder_dim * stack_size, llm_dim),
            nn.SiLU(),
            nn.Identity(),
            nn.Linear(llm_dim, llm_dim),
            nn.LayerNorm(llm_dim, eps=1e-5),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        padding = -frames.shape[0] % self.stack_size
        stacked = F.pad(frames, (0, 0, 0, padding)).reshape(-1, frames.shape[-1] * self.stack_size)
        return self.layers(stacked)

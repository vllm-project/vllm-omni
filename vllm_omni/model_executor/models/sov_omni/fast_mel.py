# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generic zero-tail-skip Whisper log-mel extractor for low host overhead.

Hugging Face's ``WhisperFeatureExtractor(..., padding="max_length")`` always
pads every audio clip to 30 s (480,000 samples) and runs single-threaded NumPy
STFT over all 3,000 frames—even for a 2–4 s voice turn where ~90% of the window
is exact zeros. Under high concurrency this burns ~15–30 ms of GIL-holding CPU
time per request.

Because every frame past the waveform tail contains only zeros, its post-log10
clamped value is an exact mathematical constant ``(max(max_val - 8, -10) + 4) / 4``.
This module computes STFT + mel projection via GIL-releasing PyTorch ops only
over the active prefix frames, then fills the silent tail with that exact
constant—achieving identical mel features (``max_abs_diff < 1e-5``) at 10–30x
lower host CPU latency and zero GIL contention.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from transformers.models.whisper import WhisperFeatureExtractor


class FastWhisperMelExtractor:
    """Drop-in fast Whisper log-mel extractor with zero-tail skipping."""

    def __init__(self, feature_extractor: WhisperFeatureExtractor) -> None:
        self.feature_size: int = int(feature_extractor.feature_size)
        self.sampling_rate: int = int(feature_extractor.sampling_rate)
        self.hop_length: int = int(feature_extractor.hop_length)
        self.n_fft: int = int(feature_extractor.n_fft)
        self.n_samples: int = int(feature_extractor.n_samples)
        self.nb_max_frames: int = int(feature_extractor.nb_max_frames)

        # mel_filters in HF WhisperFeatureExtractor has shape (n_fft // 2 + 1, n_mels).
        mel_filters = np.asarray(feature_extractor.mel_filters, dtype=np.float32)
        if mel_filters.shape[0] == self.feature_size:
            mel_filters_t = mel_filters
        else:
            mel_filters_t = mel_filters.T
        self._mel_filters = torch.from_numpy(np.ascontiguousarray(mel_filters_t, dtype=np.float32))
        self._window = torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32)

    def extract_chunk(
        self,
        waveform: np.ndarray | torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.float32,
        compact: bool = False,
    ) -> tuple[torch.Tensor, int] | tuple[torch.Tensor, int, float]:
        """Extract one <=30 s chunk into log-mel features + valid frame count.

        When ``compact=False`` (default), returns ``(mel, valid_mel_frames)`` of
        shape ``(n_mels, nb_max_frames)`` matching HF ``WhisperFeatureExtractor``.
        When ``compact=True``, returns ``(mel_active, valid_mel_frames, fill_val)``
        containing ONLY the non-silent prefix frames ``(n_mels, active_frames)``
        plus the exact scalar constant ``fill_val`` for GPU-side tail expansion
        (cuts CPU memset, mm-hashing, IPC/SHM, and H2D transfer by ~5-8x).
        """
        if isinstance(waveform, torch.Tensor):
            wav = waveform.detach().cpu().to(dtype=torch.float32).reshape(-1)
        else:
            wav = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32)).reshape(-1)

        n_valid_samples = min(int(wav.numel()), self.n_samples)
        if n_valid_samples < wav.numel():
            wav = wav[:n_valid_samples]

        # HF WhisperFeatureExtractor attention_mask marks sample indices < n_valid_samples
        # and downsamples via attention_mask[:, ::hop_length].sum() == ceil(n / hop).
        valid_mel_frames = max(1, min(self.nb_max_frames, (n_valid_samples + self.hop_length - 1) // self.hop_length))

        # Every STFT frame t with center=True reads samples [t*hop - n_fft//2, t*hop + n_fft//2).
        # Any frame with t*hop - n_fft//2 >= n_valid_samples sees pure zeros.
        half_fft = self.n_fft // 2
        if n_valid_samples == 0:
            # All-zero input: log10(1e-10) = -10.0 -> (-10 + 4) / 4 = -1.5 everywhere.
            if compact:
                return torch.full((self.feature_size, 1), -1.5, dtype=out_dtype), 1, -1.5
            return torch.full((self.feature_size, self.nb_max_frames), -1.5, dtype=out_dtype), 1

        # Active frames needed so boundary frames match full 480,000 zero-padding identically.
        active_frames = min(
            self.nb_max_frames,
            math.ceil((n_valid_samples + half_fft) / self.hop_length) + 1,
        )

        if active_frames >= self.nb_max_frames:
            padded = torch.zeros(self.n_samples, dtype=torch.float32)
            padded[:n_valid_samples] = wav
            stft = torch.stft(
                padded,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=self._window,
                center=True,
                return_complex=True,
            )
            stft_s = stft[..., :-1]
            magnitudes = stft_s.real.square().add_(stft_s.imag.square())
            mel_spec = self._mel_filters @ magnitudes
            log_spec = torch.clamp(mel_spec, min=1e-10).log10_()
            max_val = float(log_spec.max().item())
            floor_val = max(max_val - 8.0, -10.0)
            log_spec = torch.clamp(log_spec, min=floor_val)
            log_spec.add_(4.0).mul_(0.25)
            out_full = log_spec.to(dtype=out_dtype)
            if compact:
                return out_full, valid_mel_frames, (floor_val + 4.0) * 0.25
            return out_full, valid_mel_frames

        # Short-clip fast path: pad only enough zeros to cover `active_frames`
        # plus right-side STFT half-window so reflect-pad never touches non-zero samples.
        active_samples = min(self.n_samples, active_frames * self.hop_length + half_fft)
        padded = torch.zeros(active_samples, dtype=torch.float32)
        padded[:n_valid_samples] = wav

        stft = torch.stft(
            padded,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self._window,
            center=True,
            return_complex=True,
        )
        stft_s = stft[..., :active_frames]
        magnitudes = stft_s.real.square().add_(stft_s.imag.square())
        mel_active = self._mel_filters @ magnitudes
        log_active = torch.clamp(mel_active, min=1e-10).log10_()
        max_val = float(log_active.max().item())
        floor_val = max(max_val - 8.0, -10.0)
        log_active = torch.clamp(log_active, min=floor_val)
        log_active.add_(4.0).mul_(0.25)

        fill_val = (floor_val + 4.0) * 0.25
        if compact:
            return log_active.to(dtype=out_dtype).contiguous(), valid_mel_frames, fill_val

        out = torch.empty((self.feature_size, self.nb_max_frames), dtype=out_dtype)
        out[:, :active_frames].copy_(log_active.to(dtype=out_dtype))
        out[:, active_frames:].fill_(fill_val)
        return out, valid_mel_frames

    def extract_batch(
        self,
        audios: Sequence[np.ndarray | torch.Tensor],
        *,
        encoder_ds_factor: int = 2,
        stack_factor: int = 8,
        out_dtype: torch.dtype = torch.float32,
        compact: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Chunk and extract a list of 16 kHz mono waveforms into Ultravox feature tensors."""
        all_chunks: list[torch.Tensor] = []
        all_lens: list[int] = []
        all_token_lens: list[int] = []
        all_num_chunks: list[int] = []
        all_fills: list[float] = []

        win = self.n_samples
        for wav in audios:
            if isinstance(wav, torch.Tensor):
                arr = wav.detach().cpu().float().numpy()
            else:
                arr = np.asarray(wav, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            n = max(1, math.ceil(len(arr) / win))
            all_num_chunks.append(n)
            for i in range(n):
                seg = arr[i * win : (i + 1) * win]
                if compact:
                    mel, valid_mel_frames, fill_val = self.extract_chunk(seg, out_dtype=out_dtype, compact=True)
                    all_fills.append(float(fill_val))
                else:
                    mel, valid_mel_frames = self.extract_chunk(seg, out_dtype=out_dtype, compact=False)
                enc_len = (valid_mel_frames - 1) // encoder_ds_factor + 1
                tok_len = (enc_len + stack_factor - 1) // stack_factor
                all_chunks.append(mel)
                all_lens.append(self.nb_max_frames)
                all_token_lens.append(int(tok_len))

        if len(all_chunks) == 1:
            audio_features = all_chunks[0].unsqueeze(0)
        elif compact:
            max_active = max(c.shape[-1] for c in all_chunks)
            audio_features = torch.empty((len(all_chunks), self.feature_size, max_active), dtype=out_dtype)
            for idx, (chunk, fill_val) in enumerate(zip(all_chunks, all_fills)):
                t = chunk.shape[-1]
                audio_features[idx, :, :t].copy_(chunk)
                if t < max_active:
                    audio_features[idx, :, t:].fill_(fill_val)
        else:
            audio_features = torch.stack(all_chunks, dim=0)

        out_dict: dict[str, torch.Tensor] = {
            "audio_features": audio_features,
            "audio_lens": torch.tensor(all_lens, dtype=torch.long),
            "audio_token_len": torch.tensor(all_token_lens, dtype=torch.long),
            "audio_num_chunks": torch.tensor(all_num_chunks, dtype=torch.long),
        }
        if compact:
            out_dict["audio_pad_fill"] = torch.tensor(all_fills, dtype=torch.float32)
        return out_dict

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FP32 feature extraction for the normalized mono 24 kHz runtime references."""

import wave
from functools import lru_cache

import numpy as np
import torch
import torchaudio
from torch.nn import functional as F
from torchaudio.compliance import kaldi
from vllm.triton_utils import tl, triton

from vllm_omni.model_executor.models.cosyvoice3.utils import mel_spectrogram
from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import _h2d_async


@triton.jit
def _sinc_24k_to_16k(
    samples,
    coefficients,
    output,
    samples_in: tl.constexpr,
    samples_out: tl.constexpr,
    width: tl.constexpr,
    taps: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(1)
    index = tl.program_id(0) * block + tl.arange(0, block)
    first = index // 2 * 3 - width
    result = tl.full((block,), 0.0, tl.float32)
    for tap in tl.static_range(taps):
        src = first + tap
        value = tl.load(samples + row * samples_in + src, (src >= 0) & (src < samples_in), 0.0)
        weight = tl.load(coefficients + (index % 2) * taps + tap)
        result = tl.fma(value, weight, result)
    tl.store(output + row * samples_out + index, result, index < samples_out)


@lru_cache(maxsize=8)
def _reference_constants(device):
    from s3tokenizer.utils import _mel_filters

    resampler = torchaudio.transforms.Resample(24000, 16000, dtype=torch.float32)
    npu_resampler = resampler.to(device) if device.type == "npu" else None
    window = torch.hann_window(400, dtype=torch.float32).to(device)
    povey = torch.hann_window(400, periodic=False, dtype=torch.float32).pow(0.85).to(device)
    kaldi_filter, _ = kaldi.get_mel_banks(80, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0)
    return (
        resampler.kernel.to(device),
        resampler.width,
        npu_resampler,
        _mel_filters(device, 128),
        window,
        povey,
        F.pad(kaldi_filter, (0, 1)).T.contiguous().to(device),
    )


def reference_dsp_24k(waves, device):
    return reference_dsp_waveforms(_h2d_async(torch.stack(waves), device))


def reference_dsp_waveforms(wave):
    device = wave.device
    kernel, width, npu_resampler, mel_filter, window, povey, kaldi_filter = _reference_constants(device)
    rows, samples = wave.shape
    if npu_resampler is not None:
        audio = npu_resampler(wave)
    else:
        out_length = (samples * 2 + 2) // 3
        audio = wave.new_empty((rows, out_length))
        _sinc_24k_to_16k[(triton.cdiv(out_length, 256), rows)](
            wave, kernel, audio, samples, out_length, width, kernel.shape[-1], 256
        )

    spectrum = torch.stft(audio, 400, 160, window=window, return_complex=True)
    mel = (mel_filter @ spectrum[..., :-1].abs().square()).clamp_min_(1e-10).log10_()
    mel = (torch.maximum(mel, mel.amax((-2, -1), keepdim=True) - 8.0) + 4.0) / 4.0
    lengths = torch.full((rows,), mel.shape[-1], device=device, dtype=torch.int32)

    frames = audio.unfold(-1, 400, 160)
    frames = frames - frames.mean(-1, keepdim=True)
    frames = frames - 0.97 * torch.cat((frames[..., :1], frames[..., :-1]), dim=-1)
    power = torch.fft.rfft(frames * povey, 512).abs().square()
    speaker = (power @ kaldi_filter).clamp_min_(torch.finfo(torch.float32).eps).log_()
    speaker -= speaker.mean(1, keepdim=True)
    prompt = mel_spectrogram(wave, 1920, 80, 24000, 480, 1920, 0, 8000, False).transpose(1, 2)
    return mel, lengths, speaker, prompt


def read_normalized_reference(cache_id: str, path: str) -> torch.Tensor | None:
    if not cache_id.startswith("runtime-ref-"):
        return None
    try:
        with wave.open(str(path), "rb") as source:
            frames = source.getnframes()
            if (
                source.getsampwidth() != 2
                or source.getcomptype() != "NONE"
                or source.getframerate() != 24000
                or source.getnchannels() != 1
                or not 1920 <= frames <= 30 * 24000
            ):
                return None
            raw = source.readframes(frames)
    except (wave.Error, EOFError, OSError):
        return None
    if len(raw) != 2 * frames:
        return None
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    samples *= np.float32(2**-15)
    return torch.from_numpy(samples)


def read_normalized_references(keys):
    waves = []
    for cache_id, path in keys:
        samples = read_normalized_reference(cache_id, path)
        if samples is None or (waves and samples.numel() != waves[0].numel()):
            return None
        waves.append(samples)
    return waves

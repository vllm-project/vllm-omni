# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audio-only multimodal processing for Qwen4 prefill."""

from functools import lru_cache

import numpy as np
import torch
from transformers import BatchFeature
from transformers.audio_utils import hertz_to_mel, mel_filter_bank, mel_to_hertz
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
)

AUDIO_PAD = "<|audio_pad|>"


@lru_cache(maxsize=1)
def _mel_filters():
    # Pre-5.26 mel_filter_bank lacks dtype. Round to FP32 before Slaney
    # normalization, matching the training frontend without importing librosa.
    bank = mel_filter_bank(257, 128, 0, 8000, 16000, mel_scale="slaney").astype(np.float32)
    edges = mel_to_hertz(np.linspace(0, hertz_to_mel(8000, mel_scale="slaney"), 130), mel_scale="slaney")
    bank *= 2.0 / (edges[2:] - edges[:-2])
    return torch.from_numpy(bank.T.copy())


def extract_audio(waves):
    if not len(waves) or any(np.ndim(x) != 1 or not 320 <= len(x) <= 480000 or not np.isfinite(x).all() for x in waves):
        raise ValueError("Expected finite mono audio of 20 ms to 30 seconds at 16 kHz")
    # The unbiased variance needs at least two valid frames. Seed dither by
    # clip length, independently of batching and of the generation RNG.
    samples = []
    for wave in waves:
        noise = torch.randn(len(wave), generator=torch.Generator().manual_seed(len(wave)), dtype=torch.float32)
        x = torch.as_tensor(wave, dtype=torch.float32) + 1e-5 * noise
        samples.append(torch.cat((x[:1], x[1:] - 0.97 * x[:-1])))
    padded = torch.nn.utils.rnn.pad_sequence(samples, batch_first=True)
    stft = torch.stft(
        padded,
        512,
        160,
        400,
        torch.hann_window(400, periodic=False, dtype=torch.float32),
        pad_mode="constant",
        return_complex=True,
    )
    power = torch.view_as_real(stft).square().sum(-1).sqrt().square()
    mel = (_mel_filters() @ power + 2**-24).log().transpose(1, 2)
    lengths = torch.tensor([len(w) // 160 for w in waves])[:, None]
    mask = torch.arange(mel.size(1)) < lengths
    valid = mask.unsqueeze(-1)
    mean = ((mel * valid).sum(1) / lengths).unsqueeze(1)
    var = (((mel - mean).square() * valid).sum(1) / (lengths - 1)).unsqueeze(1)
    features = (mel - mean) / (var.sqrt() + 1e-5) * valid
    # Three stride-2 convolutions followed by frame pairing, each rounding up.
    return BatchFeature(
        {
            "audio_features": features,
            "audio_mask": mask,
            "audio_lengths": (mask.sum(-1) + 15) // 16,
        }
    )


class SherryInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self):
        return {"audio": None}

    def get_data_parser(self):
        return MultiModalDataParser(target_sr=16000, target_channels=1)


class SherryDummyInputs(BaseDummyInputsBuilder[SherryInfo]):
    def get_dummy_text(self, mm_counts):
        return AUDIO_PAD * mm_counts.get("audio", 0)

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        return {
            "audio": self._get_dummy_audios(
                length=480000, num_audios=mm_counts.get("audio", 0), overrides=mm_options.get("audio")
            )
        }


class SherryProcessor(BaseMultiModalProcessor[SherryInfo]):
    def _call_hf_processor(self, hf_data, hf_kwargs):
        return extract_audio(hf_data["audio"])

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return {
            "audio_features": MultiModalFieldConfig.batched("audio"),
            "audio_mask": MultiModalFieldConfig.batched("audio"),
            "audio_lengths": MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        }

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        # vLLM requests updates only for cache misses. Cached clips already
        # carry their placeholder spans and have no fresh audio_lengths.
        if not mm_items.get_count("audio", strict=False):
            return []
        pad = self.info.get_tokenizer().convert_tokens_to_ids(AUDIO_PAD)
        if pad != 248076:
            raise ValueError("Unexpected Qwen4 audio pad")
        lengths = out_mm_kwargs.get_data()["audio_lengths"]
        return [PromptReplacement(modality="audio", target=[pad], replacement=lambda i: [pad] * int(lengths[i]))]

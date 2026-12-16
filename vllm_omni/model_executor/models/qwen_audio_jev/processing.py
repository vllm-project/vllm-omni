# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Multimodal processing for Qwen-Audio-3.1-Jev-Tiny audio decisions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import torch
from transformers import BatchFeature
from vllm.config.multimodal import BaseDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
)

from vllm_omni.inputs.mm_processor import OmniMultiModalProcessor
from vllm_omni.model_executor.models.qwen_audio_jev.audio import (
    HOP_LENGTH,
    N_MELS,
    SAMPLE_RATE,
    JevMelFrontend,
    audio_downsample_rate,
    audio_token_count,
)
from vllm_omni.model_executor.models.qwen_audio_jev.configuration_qwen_audio_jev import QwenAudioJevConfig

AUDIO_PAD_TOKEN = "<|audio_pad|>"
DECISION_TOKEN = "<decide>"
DECISION_SPEC_KEY = "jev_decision"
MAX_AUDIO_CLIPS = 2


class JevProcessingInfo(BaseProcessingInfo):
    """Processing metadata for a Jev-Tiny checkpoint."""

    def get_hf_config(self) -> QwenAudioJevConfig:
        return cast(QwenAudioJevConfig, self.ctx.model_config.hf_config)

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(target_sr=SAMPLE_RATE, target_channels=1)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": MAX_AUDIO_CLIPS}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int] | None = None,
    ) -> Mapping[str, int]:
        mm_counts = mm_counts or {}
        if mm_counts.get("audio", 0) <= 0:
            return {}
        return {"audio": max(1, int(seq_len))}

    def audio_token_ids(self) -> tuple[int, int]:
        """Return the tokenizer ids of the audio placeholder and decision marker."""
        vocab = self.get_tokenizer().get_vocab()
        ids: list[int] = []
        for token in (AUDIO_PAD_TOKEN, DECISION_TOKEN):
            token_id = vocab.get(token)
            if token_id is None:
                raise ValueError(f"Qwen-Audio-3.1-Jev tokenizer is missing the required token {token!r}")
            ids.append(int(token_id))
        return ids[0], ids[1]

    def audio_counts(self) -> tuple[int, int]:
        """Return ``(window_size, mel_frames_per_token)`` of the audio tower."""
        audio_config = self.get_hf_config().audio_config
        return int(audio_config["window_size"]), audio_downsample_rate(audio_config)


class JevDummyInputsBuilder(BaseDummyInputsBuilder[JevProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return AUDIO_PAD_TOKEN * int(mm_counts.get("audio", 0))

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions] | None = None,
    ) -> MultiModalDataDict:
        num_audios = int(mm_counts.get("audio", 0))
        if not num_audios:
            return {}
        _, mel_frames_per_token = self.info.audio_counts()
        audio_length = max(1, int(seq_len)) * mel_frames_per_token * HOP_LENGTH
        overrides = mm_options.get("audio") if mm_options else None
        return {"audio": self._get_dummy_audios(length=audio_length, num_audios=num_audios, overrides=overrides)}


class JevMultiModalProcessor(OmniMultiModalProcessor[JevProcessingInfo]):
    """Turn raw waveforms into log-mel features and expand audio placeholders."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._frontend = JevMelFrontend()

    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        if mm_kwargs:
            raise ValueError("Qwen-Audio-3.1-Jev does not support multimodal processor overrides")
        audios = mm_data.get("audios") or mm_data.get("audio") or []
        if not audios:
            return BatchFeature({})
        audios = cast(Sequence[object], audios)
        if len(audios) > MAX_AUDIO_CLIPS:
            raise ValueError(f"Qwen-Audio-3.1-Jev accepts one or two audio clips per request; got {len(audios)}")
        window_size, mel_frames_per_token = self.info.audio_counts()
        features: list[torch.Tensor] = []
        lengths: list[int] = []
        token_counts: list[int] = []
        for item in audios:
            waveform = item[0] if isinstance(item, tuple) else item
            if isinstance(waveform, torch.Tensor):
                waveform = waveform.detach().cpu().to(torch.float32).numpy()
            mel = self._frontend(np.asarray(waveform, dtype=np.float32))
            frames = int(mel.shape[0])
            if frames < 1:
                raise ValueError("Audio clip is too short to produce any mel frames at 16 kHz")
            features.append(mel)
            lengths.append(frames)
            token_counts.append(
                audio_token_count(frames, window_size=window_size, downsample_rate=mel_frames_per_token)
            )
        max_frames = max(lengths)
        padded = torch.zeros((len(features), max_frames, N_MELS), dtype=torch.float32)
        for index, mel in enumerate(features):
            padded[index, : mel.shape[0]] = mel
        return BatchFeature(
            {
                "input_features": padded,
                "feature_lengths": torch.tensor(lengths, dtype=torch.long),
                "audio_token_counts": torch.tensor(token_counts, dtype=torch.long),
            }
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {
            "input_features": MultiModalFieldConfig.batched("audio"),
            "feature_lengths": MultiModalFieldConfig.batched("audio"),
            "audio_token_counts": MultiModalFieldConfig.batched("audio"),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        audio_pad_id, _ = self.info.audio_token_ids()
        token_counts = out_mm_kwargs.get_data().get("audio_token_counts")
        counts = (
            None
            if token_counts is None
            else (token_counts.flatten().tolist() if hasattr(token_counts, "flatten") else list(token_counts))
        )

        def get_replacement(item_idx: int) -> list[int]:
            if counts is None:
                raise ValueError(f"Audio item {item_idx} produced no token counts")
            count = int(counts[item_idx])
            if count < 1:
                raise ValueError(f"Audio item {item_idx} produced no embeddings")
            return [audio_pad_id] * count

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_pad_id],
                replacement=get_replacement,
            )
        ]


__all__ = [
    "AUDIO_PAD_TOKEN",
    "DECISION_SPEC_KEY",
    "DECISION_TOKEN",
    "JevDummyInputsBuilder",
    "JevMultiModalProcessor",
    "JevProcessingInfo",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Build audio inputs and replace the middle of each audio marker."""

from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import cast

import numpy as np
from transformers import BatchFeature, HYV3Config, WhisperFeatureExtractor
from vllm.config.multimodal import BaseDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import BaseDummyInputsBuilder, BaseProcessingInfo, PromptReplacement

from vllm_omni.inputs.mm_processor import OmniMultiModalProcessor

from .audio import audio_token_count, extract_mel

AUDIO_SLOT = "<｜hy_place▁holder▁no▁5｜>"
AUDIO_PLACEHOLDER = f"<｜hy_place▁holder▁no▁6｜>{AUDIO_SLOT}<｜hy_place▁holder▁no▁8｜>"


class HySimulMTProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> HYV3Config:
        return self.ctx.get_hf_config(HYV3Config)

    def get_hf_processor(self, **kwargs: object) -> None:
        return None

    @cached_property
    def feature_extractor(self) -> WhisperFeatureExtractor:
        audio = self.get_hf_config().audio_config
        return WhisperFeatureExtractor(
            feature_size=audio["num_mel_bins"],
            sampling_rate=audio["sample_rate"],
            hop_length=audio["hop_length"],
            chunk_length=audio["max_samples"] // audio["sample_rate"],
            return_attention_mask=True,
        )

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(target_sr=self.feature_extractor.sampling_rate, target_channels=1)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": 1}

    def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Mapping[str, int]) -> Mapping[str, int]:
        audio = self.get_hf_config().audio_config
        return {"audio": audio_token_count(audio["max_samples"] // audio["hop_length"], audio)}


class HySimulMTDummyInputsBuilder(BaseDummyInputsBuilder[HySimulMTProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return AUDIO_PLACEHOLDER * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions] | None = None,
    ) -> MultiModalDataDict:
        return {
            "audio": self._get_dummy_audios(
                length=self.info.get_hf_config().audio_config["max_samples"],
                num_audios=mm_counts.get("audio", 0),
                overrides=(mm_options or {}).get("audio"),
            )
        }


class HySimulMTMultiModalProcessor(OmniMultiModalProcessor[HySimulMTProcessingInfo]):
    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        audio = self.info.get_hf_config().audio_config
        extractor = self.info.feature_extractor
        mels = []
        items = cast(Sequence[np.ndarray | tuple[np.ndarray, int]], mm_data.get("audios", []))
        for item in items:
            waveform, sample_rate = item if isinstance(item, tuple) else (item, extractor.sampling_rate)
            mels.append(extract_mel(np.asarray(waveform), sample_rate, audio["max_samples"], extractor))
        return BatchFeature({"audio_mel": mels})

    def _get_mm_fields_config(
        self, hf_inputs: BatchFeature, hf_processor_mm_kwargs: Mapping[str, object]
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {"audio_mel": MultiModalFieldConfig.batched("audio")}

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptReplacement]:
        config = self.info.get_hf_config()
        token_id = config.audio_token_id

        def replacement(item_idx: int) -> list[int]:
            frames = out_mm_kwargs["audio"][item_idx]["audio_mel"].data.shape[-1]
            return [token_id] * audio_token_count(frames, config.audio_config)

        return [PromptReplacement(modality="audio", target=[token_id], replacement=replacement)]

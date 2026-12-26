# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Multimodal audio processor for Zonos3-Small (/v1/chat/completions with audio inputs)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from transformers import BatchFeature
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)

from vllm_omni.model_executor.models.zonos3_small.constants import (
    CONTEXT_AUDIO_TOKEN_ID,
    REFCOMP_X_USER,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
)


def audio_context_rows(num_samples_44k: int, x: int = REFCOMP_X_USER) -> int:
    """Number of compressed ``refcomp`` context rows for a 44.1 kHz clip."""
    num_frames = max(1, math.ceil(max(1, num_samples_44k) / SAMPLES_PER_FRAME))
    return -(-num_frames // x)


class Zonos3SmallProcessingInfo(BaseProcessingInfo):
    """Multimodal processing metadata for Zonos3-Small (44.1 kHz mono audio)."""

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None}

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(target_sr=SAMPLE_RATE_HZ, target_channels=1)


class Zonos3SmallDummyInputsBuilder(BaseDummyInputsBuilder[Zonos3SmallProcessingInfo]):
    """Synthetic audio inputs for vLLM multimodal profiling."""

    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return "⟨audio⟩⟨context_audio⟩" * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        del seq_len
        num_audios = mm_counts.get("audio", 0)
        if num_audios == 0:
            return {}
        return {
            "audio": self._get_dummy_audios(
                length=SAMPLES_PER_FRAME * 300,
                num_audios=num_audios,
                overrides=(mm_options or {}).get("audio"),
            )
        }


class Zonos3SmallMultiModalProcessor(BaseMultiModalProcessor[Zonos3SmallProcessingInfo]):
    """Expands ``⟨context_audio⟩`` tokens to compressed ``refcomp`` rows and attaches 44.1 kHz waveforms."""

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        del hf_kwargs
        tokenizer = self.info.get_tokenizer()
        prompt = hf_data.get("text", "")
        prompt_text = prompt[0] if isinstance(prompt, list) and prompt else (prompt if isinstance(prompt, str) else "")
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        out: dict[str, object] = {"input_ids": torch.tensor([prompt_ids], dtype=torch.long)}

        raw_audios = hf_data.get("audios") or hf_data.get("audio")
        if isinstance(raw_audios, (list, tuple)) and raw_audios:
            wavs: list[torch.Tensor] = []
            lengths: list[int] = []
            for item in raw_audios:
                arr = item[0] if isinstance(item, tuple) else item
                wav = torch.as_tensor(np.asarray(arr, dtype=np.float32)).reshape(-1).contiguous()
                wavs.append(wav)
                lengths.append(int(wav.shape[0]))
            out["audio_wavs"] = wavs
            out["audio_num_samples"] = torch.tensor(lengths, dtype=torch.long)
        return BatchFeature(out)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        del hf_processor_mm_kwargs
        if "audio_wavs" not in hf_inputs:
            return {}
        return {
            "audio_wavs": MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
            "audio_num_samples": MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        del mm_items, hf_processor_mm_kwargs
        if "audio" not in out_mm_kwargs:
            return []
        data = out_mm_kwargs.get_data()
        raw_lengths = data["audio_num_samples"]
        lengths = raw_lengths.tolist() if isinstance(raw_lengths, torch.Tensor) else [int(x) for x in raw_lengths]
        hf_cfg = self.info.get_hf_config()
        x_user = int(
            getattr(hf_cfg, "refcomp_x_user", None) or getattr(hf_cfg, "refcomp_x_asr", None) or REFCOMP_X_USER
        )

        def replacement(index: int) -> PromptUpdateDetails:
            n_rows = audio_context_rows(int(lengths[index]), x=x_user)
            return PromptUpdateDetails.select_token_id(
                [CONTEXT_AUDIO_TOKEN_ID] * n_rows, embed_token_id=CONTEXT_AUDIO_TOKEN_ID
            )

        return [
            PromptReplacement(
                modality="audio",
                target=[CONTEXT_AUDIO_TOKEN_ID],
                replacement=replacement,
            )
        ]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Higgs STT 3 (bosonai/higgs-audio-v3-stt) ASR integration."""

from vllm_omni.model_executor.models.higgs_stt_3.higgs_stt_3 import (
    HiggsAudio3Model,
    HiggsAudioEncoder,
    HiggsAudioFeatureProjector,
    get_audio_output_length,
)

__all__ = [
    "HiggsAudio3Model",
    "HiggsAudioEncoder",
    "HiggsAudioFeatureProjector",
    "get_audio_output_length",
]

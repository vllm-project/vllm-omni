# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Prepare whole-utterance audio for the upstream GLM-ASR transcription model."""

from typing import Any, cast

import numpy as np
import numpy.typing as npt
from vllm.config import ModelConfig
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.inputs import TokensPrompt
from vllm.model_executor.models.glmasr import GlmAsrForConditionalGeneration
from vllm.multimodal.audio import AudioResampler

_INVALID_AUDIO_MSG = "GLM-ASR requires a non-empty finite floating-point mono waveform and a positive sample rate"


def build_glmasr_prompt(
    model_config: ModelConfig, waveform: npt.NDArray[np.floating[Any]], sample_rate: int
) -> TokensPrompt:
    """Build the native token prompt for a mono waveform at its original sample rate."""
    try:
        raw = np.asarray(waveform)
    except (TypeError, ValueError) as exc:
        raise ValueError(_INVALID_AUDIO_MSG) from exc
    if sample_rate <= 0 or raw.ndim != 1 or not raw.size or not np.issubdtype(raw.dtype, np.floating):
        raise ValueError(_INVALID_AUDIO_MSG)
    with np.errstate(over="ignore"):
        samples = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(samples).all():
        raise ValueError(_INVALID_AUDIO_MSG)
    model = GlmAsrForConditionalGeneration
    config = model.get_speech_to_text_config(model_config, "transcribe")
    audio = AudioResampler(target_sr=config.sample_rate, method=config.audio_resample_method or "pyav").resample(
        samples, orig_sr=sample_rate
    )
    params = SpeechToTextParams(audio=audio, stt_config=config, model_config=model_config, task_type="transcribe")
    return cast(TokensPrompt, model.get_generation_prompt(params))

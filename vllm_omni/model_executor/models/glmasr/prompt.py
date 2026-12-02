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


def build_glmasr_prompt(
    model_config: ModelConfig, waveform: npt.NDArray[np.floating[Any]], sample_rate: int
) -> TokensPrompt:
    """Build the native token prompt for a mono waveform at its original sample rate."""
    samples = np.asarray(waveform, dtype=np.float32)
    if sample_rate <= 0 or samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("GLM-ASR requires a non-empty finite mono waveform and a positive sample rate")
    model = GlmAsrForConditionalGeneration
    config = model.get_speech_to_text_config(model_config, "transcribe")
    audio = AudioResampler(target_sr=config.sample_rate, method=config.audio_resample_method or "pyav").resample(
        samples, orig_sr=sample_rate
    )
    params = SpeechToTextParams(audio=audio, stt_config=config, model_config=model_config, task_type="transcribe")
    return cast(TokensPrompt, model.get_generation_prompt(params))

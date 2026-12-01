# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage input processor for the diarizer stage after an ASR forced aligner.

The diarizer reads the original request audio, not the aligner output: the
aligner stage only orders it after the transcript. A transcription request
split into chunks attaches the start of the next chunk to each chunk prompt
under :data:`DIARIZATION_CONTEXT_KEY`, so diarization windows that start in
this chunk run over audio past its end.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from vllm.multimodal.audio import resample_audio_scipy

from vllm_omni.model_executor.models.pyannote_diarization.configuration_pyannote_diarization import (
    PyannoteDiarizationConfig,
)
from vllm_omni.model_executor.models.pyannote_diarization.pyannote_diarization import (
    AUDIO_KEY,
    CONTEXT_SAMPLES_KEY,
)
from vllm_omni.model_executor.stage_input_processors.forced_aligner import prompt_audio

DIARIZATION_MODALITY = "diarization"
# Original-prompt key holding the audio after the chunk, at the chunk's sample rate.
DIARIZATION_CONTEXT_KEY = "diarization_context"


def aligner2diarizer(
    source_outputs: list[Any],
    prompt: Any = None,
    _requires_multimodal_data: bool = False,
    next_stage_hf_config: PyannoteDiarizationConfig | None = None,
) -> list[Any]:
    from vllm_omni.inputs.data import OmniTokensPrompt

    if next_stage_hf_config is None:
        raise ValueError("The diarizer stage input processor requires the diarizer model config")
    target_rate = int(next_stage_hf_config.sample_rate)
    diarizer_inputs: list[OmniTokensPrompt] = []
    for i, src in enumerate(source_outputs):
        if not getattr(src, "finished", False):
            continue
        source_prompt = prompt[i] if isinstance(prompt, list) else prompt
        waveform, sample_rate = prompt_audio(source_prompt)
        context = source_prompt.get(DIARIZATION_CONTEXT_KEY)
        context = np.zeros(0, np.float32) if context is None else np.asarray(context, dtype=np.float32).reshape(-1)
        audio = np.concatenate([waveform, context])
        context_samples = len(context)
        if sample_rate != target_rate:
            audio = resample_audio_scipy(audio, orig_sr=sample_rate, target_sr=target_rate)
            context_samples = round(context_samples * target_rate / sample_rate)
        diarizer_inputs.append(
            OmniTokensPrompt(
                # The stage is one forward pass over the payload; the token only schedules it.
                prompt_token_ids=[0],
                additional_information={
                    AUDIO_KEY: torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)),
                    CONTEXT_SAMPLES_KEY: int(context_samples),
                },
            )
        )
    return diarizer_inputs

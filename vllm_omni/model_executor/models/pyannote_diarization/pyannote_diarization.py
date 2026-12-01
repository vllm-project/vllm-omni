# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Diarizer stage: per-window speaker data of pyannote/speaker-diarization-3.1.

For each request (one audio chunk) the stage slides 10 s windows over the
chunk, runs segmentation-3.0 on every window and embeds each active local
speaker of each window with WeSpeaker ResNet34. Clustering the windows into
global speakers needs every chunk of the recording, so it runs once per
transcription request in the serving layer
(:func:`vllm_omni.model_executor.models.pyannote_diarization.clustering.diarize`).

Inputs arrive in ``model_intermediate_buffer`` per request: ``audio`` (float
waveform at 16 kHz: the chunk, then ``context_samples`` of the following
audio). Outputs per request, under ``diarization.``: ``segmentation`` [windows,
frames, 3] uint8, ``embeddings`` [windows, 3, 256] float32, ``starts``
[windows] float32 in seconds from the chunk start.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.logger import init_logger

from vllm_omni.model_executor.models.output_templates import OmniOutput

from .segmentation import NUM_LOCAL_SPEAKERS, SAMPLE_RATE, PyanNet, to_multilabel, windows
from .wespeaker import ResNet34, compute_fbank

logger = init_logger(__name__)

# WeSpeaker uses a speaker's non-overlapped frames only when they cover at
# least this many samples of the window.
MIN_CLEAN_SAMPLES = 400
# Windows per embedding forward; bounds activation memory for long chunks.
EMBEDDING_BATCH = 32

AUDIO_KEY = "audio"
CONTEXT_SAMPLES_KEY = "context_samples"
# Output key root; serving reads ``diarization.<name>`` for each name.
OUTPUT_ROOT = "diarization"
OUTPUT_NAMES = ("segmentation", "embeddings", "starts")


def embedding_masks(segmentations: torch.Tensor, window_samples: int) -> torch.Tensor:
    """Binary segmentations [windows, frames, speakers] -> pooling weights [windows, speakers, frames].

    A speaker's frames that overlap no other speaker, when there are enough of
    them, else all its frames.
    """
    num_frames = segmentations.shape[1]
    min_frames = math.ceil(num_frames * MIN_CLEAN_SAMPLES / window_samples)
    clean = segmentations * (segmentations.sum(dim=2, keepdim=True) < 2)
    use_clean = clean.sum(dim=1, keepdim=True) > min_frames
    return torch.where(use_clean, clean, segmentations).transpose(1, 2).float()


class PyannoteDiarizationModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        if config.sample_rate != SAMPLE_RATE:
            raise ValueError(f"pyannote diarization runs at {SAMPLE_RATE} Hz; config sample_rate={config.sample_rate}")
        self.window_samples = int(round(config.window_seconds * SAMPLE_RATE))
        self.step_samples = int(round(config.step_seconds * SAMPLE_RATE))

        self.have_multimodal_outputs = True
        self.has_preprocess = False
        self.has_postprocess = False
        self.requires_raw_input_tokens = True

        self.segmentation = PyanNet()
        self.embedding = ResNet34()

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        # The stage reads audio from the request payload; its single prompt token carries nothing.
        return torch.zeros((input_ids.shape[0], 1), device=input_ids.device, dtype=torch.float32)

    def compute_logits(self, hidden_states: Any, sampling_metadata: Any = None) -> None:
        return None

    @torch.no_grad()
    def speaker_data(self, waveform: torch.Tensor, context_samples: int) -> dict[str, torch.Tensor]:
        """One chunk (plus context) -> segmentation, embeddings and window starts of that chunk."""
        device = next(self.parameters()).device
        waveform = waveform.to(device=device, dtype=torch.float32).reshape(-1)
        if not 0 <= context_samples < max(waveform.shape[0], 1):
            raise ValueError(f"context_samples={context_samples} for {waveform.shape[0]} audio samples")
        # Without context the chunk ends the recording: pyannote's own window layout, last window padded.
        starts_before = waveform.shape[0] - context_samples if context_samples else None
        chunks, starts = windows(waveform, self.window_samples, self.step_samples, starts_before)
        segmentation = to_multilabel(self.segmentation(chunks[:, None]))
        masks = embedding_masks(segmentation, self.window_samples)
        fbank = compute_fbank(chunks)
        embeddings = torch.cat(
            [
                self.embedding(fbank[i : i + EMBEDDING_BATCH], masks[i : i + EMBEDDING_BATCH])
                for i in range(0, len(starts), EMBEDDING_BATCH)
            ]
        )
        return {
            "segmentation": segmentation.to(torch.uint8).cpu(),
            "embeddings": embeddings[:, :NUM_LOCAL_SPEAKERS].float().cpu(),
            "starts": torch.tensor(starts, dtype=torch.float32) / SAMPLE_RATE,
        }

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        model_intermediate_buffer: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        infos = model_intermediate_buffer if model_intermediate_buffer is not None else runtime_additional_information
        if not infos or not any(isinstance(info, dict) and AUDIO_KEY in info for info in infos):
            # Engine profiling and dummy runs carry no request payload.
            return OmniOutput(text_hidden_states=None, multimodal_outputs={})
        outputs: dict[str, list[torch.Tensor]] = {f"{OUTPUT_ROOT}.{name}": [] for name in OUTPUT_NAMES}
        for info in infos:
            if not isinstance(info, dict) or AUDIO_KEY not in info:
                raise ValueError(f"diarizer request payload has no {AUDIO_KEY!r}: {info!r}")
            data = self.speaker_data(torch.as_tensor(info[AUDIO_KEY]), int(info.get(CONTEXT_SAMPLES_KEY, 0)))
            for name, value in data.items():
                outputs[f"{OUTPUT_ROOT}.{name}"].append(value)
        return OmniOutput(text_hidden_states=None, multimodal_outputs=outputs)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        state = self.state_dict()
        loaded: set[str] = set()
        for name, tensor in weights:
            if name not in state:
                raise ValueError(f"unexpected pyannote diarization weight {name!r}")
            if state[name].shape != tensor.shape:
                raise ValueError(f"{name}: checkpoint shape {tuple(tensor.shape)} != model {tuple(state[name].shape)}")
            state[name].copy_(tensor)
            loaded.add(name)
        missing = sorted(set(state) - loaded)
        if missing:
            raise ValueError(f"pyannote diarization checkpoint lacks {len(missing)} weights, e.g. {missing[:5]}")
        return loaded

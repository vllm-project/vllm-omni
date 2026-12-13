# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Synchronous ZONOS3-Mini codec stage."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.sequence import IntermediateTensors

from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.platforms import current_omni_platform

from .sampling import NUM_CODEBOOKS
from .zac_decoder import HOP, SAMPLE_RATE, ZacDecoder

_GENERATOR = "autoencoder/generator.pt"
_HEAD = "autoencoder/heads/keep2_plain"
_CONFIG = f"{_HEAD}/config_full_unfreezeall_mr_drop30_4x10.json"
_WEIGHTS = f"{_HEAD}/step_0050000.pt"


def load_decoder(model: str, revision: str | None = None, cache_dir: str | None = None) -> ZacDecoder:
    root = Path(model)
    if not root.is_dir():
        root = Path(
            download_weights_from_hf_specific(
                model, cache_dir, [_GENERATOR, _CONFIG, _WEIGHTS], revision=revision, require_all=True
            )
        )
    cfg = json.loads((root / _CONFIG).read_text())
    with torch.device("cpu"):
        decoder = ZacDecoder(cfg["model"], cfg["head"])
    generator = torch.load(root / _GENERATOR, map_location="cpu", mmap=True, weights_only=True)
    head = torch.load(root / _WEIGHTS, map_location="cpu", mmap=True, weights_only=True)
    if generator["step"] != 600000 or head["step"] != 50000:
        raise ValueError("Unexpected ZONOS3-Mini codec checkpoint steps")
    decoder.load_release_weights(generator["generator"], head)
    return decoder.eval()


def output_pcm(waveform: torch.Tensor) -> torch.Tensor:
    waveform = waveform.float() * (10 ** (-3 / 20))
    knee = 10 ** (-1 / 20)
    width = 1 - knee
    magnitude = waveform.abs()
    limited = waveform.sign() * (knee + width * ((magnitude - knee) / width).tanh())
    return torch.where(magnitude > knee, limited, waveform)


class Zonos3Code2WavForConditionalGeneration(nn.Module):
    have_multimodal_outputs = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = vllm_config.model_config
        self.cache_dir = vllm_config.load_config.download_dir
        self.decoder: ZacDecoder | None = None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        del weights
        self.decoder = load_decoder(self.config.model, self.config.revision, self.cache_dir).to(
            device=current_omni_platform.get_torch_device(), dtype=torch.float32
        )
        return {name for name, _ in self.named_parameters()}

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        return torch.zeros((input_ids.numel(), self.config.hf_config.hidden_size), device=input_ids.device)

    def compute_logits(self, hidden_states: torch.Tensor, sampling_metadata: object | None = None) -> None:
        return None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict] | None = None,
        seq_token_counts: list[int] | None = None,
    ) -> OmniOutput:
        if self.decoder is None:
            raise RuntimeError("Zonos3Code2WavForConditionalGeneration not loaded. Call load_weights() first.")
        infos = runtime_additional_information or []
        sizes = seq_token_counts or [input_ids.numel()]
        audio = []
        for index, ids in enumerate(input_ids.flatten().split(sizes)):
            info = infos[index] if index < len(infos) else {}
            pcm = ids.new_empty((0,), dtype=torch.float32)
            if "primer_frames" in info and ids.numel() >= NUM_CODEBOOKS:
                codes = ids.reshape(-1, NUM_CODEBOOKS).T.unsqueeze(0).long()
                pcm = self.decoder(codes)[0, 0, int(info["primer_frames"]) * HOP :]
                pcm = output_pcm(pcm)
            audio.append(pcm)
        sample_rate = torch.tensor(SAMPLE_RATE, dtype=torch.int32)
        return OmniOutput(
            text_hidden_states=None, multimodal_outputs={"model_outputs": audio, "sr": [sample_rate] * len(audio)}
        )

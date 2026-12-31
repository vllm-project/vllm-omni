# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VibeVoice Realtime 0.5B cached-prompt speech generation."""

from __future__ import annotations

import copy
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import nn
from transformers.cache_utils import DynamicCache
from vllm.config import VllmConfig

from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.model_executor.models.output_templates import OmniOutput


class VibeVoiceRealtimeForConditionalGeneration(nn.Module):
    have_multimodal_outputs = True
    has_preprocess = False
    has_postprocess = False
    enable_update_additional_information = True
    requires_raw_input_tokens = True
    input_modalities = "audio"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        source = os.environ.get("VIBEVOICE_SOURCE")
        if source:
            sys.path.insert(0, source)
        from vibevoice.modular.configuration_vibevoice_streaming import VibeVoiceStreamingConfig
        from vibevoice.modular.modeling_vibevoice_streaming_inference import (
            VibeVoiceStreamingForConditionalGenerationInference,
        )
        from vibevoice.modular.modular_vibevoice_text_tokenizer import VibeVoiceTextTokenizerFast
        from vibevoice.processor.vibevoice_streaming_processor import VibeVoiceStreamingProcessor
        from vibevoice.processor.vibevoice_tokenizer_processor import VibeVoiceTokenizerProcessor

        device = vllm_config.device_config.device
        model_path = vllm_config.model_config.model
        if not os.path.isdir(model_path):
            model_path = download_weights_from_hf_specific(
                model_name_or_path=model_path,
                cache_dir=vllm_config.model_config.download_dir,
                allow_patterns=["config.json", "model.safetensors"],
                revision=vllm_config.model_config.revision,
                require_all=True,
            )
        with torch.device("cpu"):
            config = VibeVoiceStreamingConfig.from_pretrained(model_path)
            config._attn_implementation = "sdpa"
            self.model = VibeVoiceStreamingForConditionalGenerationInference(config)
            self.model.load_state_dict(load_file(f"{model_path}/model.safetensors"), strict=False)
        self.model.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
        self.model.eval()
        self.model.set_ddpm_inference_steps(num_steps=5)
        tokenizer_path = os.environ.get("VIBEVOICE_QWEN_TOKENIZER", "Qwen/Qwen2.5-0.5B")
        self.processor = VibeVoiceStreamingProcessor(
            tokenizer=VibeVoiceTextTokenizerFast.from_pretrained(tokenizer_path, local_files_only=True),
            audio_processor=VibeVoiceTokenizerProcessor(),
        )
        self.voice_preset_dir = Path(
            os.environ.get(
                "VIBEVOICE_VOICE_PRESET_DIR",
                str(Path(source or "") / "demo" / "voices" / "streaming_model"),
            )
        )
        self.device = device
        self._voice_cache: dict[str, Any] = {}

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return set()

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        return torch.zeros((input_ids.shape[0], 1), device=input_ids.device, dtype=torch.float32)

    def compute_logits(self, hidden_states: torch.Tensor | OmniOutput, sampling_metadata: Any = None) -> None:
        return None

    def get_dummy_runtime_additional_information(self, num_reqs: int) -> list[dict[str, bool]]:
        return [{"_vibevoice_realtime_dummy": True} for _ in range(max(int(num_reqs), 1))]

    def _empty_output(self, count: int = 1) -> OmniOutput:
        sample_rate = torch.tensor(24_000, dtype=torch.int32)
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={
                "model_outputs": [torch.zeros((0,), dtype=torch.float32) for _ in range(max(count, 1))],
                "sr": [sample_rate for _ in range(max(count, 1))],
            },
        )

    def _load_voice(self, voice: str) -> Any:
        if voice in self._voice_cache:
            return self._voice_cache[voice]
        if not voice or any(not (char.isalnum() or char in "-_") for char in voice):
            raise ValueError("VibeVoice voice must be a preset name containing only letters, digits, '-' or '_'")
        candidate = self.voice_preset_dir / f"{voice}.pt"
        if not candidate.is_file():
            raise ValueError(f"VibeVoice voice preset does not exist: {candidate}")
        cached_prompt = torch.load(candidate, map_location=self.device, weights_only=False)
        for output in cached_prompt.values():
            cache = output.past_key_values
            if not hasattr(cache, "layers"):
                output.past_key_values = DynamicCache(zip(cache.key_cache, cache.value_cache))
        self._voice_cache[voice] = cached_prompt
        return cached_prompt

    @staticmethod
    def _first(value: Any, default: Any = None) -> Any:
        if isinstance(value, list):
            return value[0] if value else default
        return value if value is not None else default

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        infos = runtime_additional_information or kwargs.get("additional_information") or []
        if not infos:
            raise ValueError("VibeVoice realtime requires text in additional information")
        if all(isinstance(info, dict) and info.get("_vibevoice_realtime_dummy") for info in infos):
            return self._empty_output(len(infos))

        audios: list[torch.Tensor] = []
        sample_rate = torch.tensor(24_000, dtype=torch.int32)
        for info in infos:
            text = self._first(info.get("text"), "")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("VibeVoice realtime requires non-empty text")
            voice = self._first(info.get("voice"), "en-Carter_man")
            max_new_tokens = int(self._first(info.get("max_new_tokens"), 16))
            cfg_scale = float(self._first(info.get("cfg_scale"), 1.5))
            cached_prompt = self._load_voice(str(voice))
            inputs = self.processor.process_input_with_cached_prompt(
                text=text,
                cached_prompt=cached_prompt,
                padding=True,
                return_tensors="pt",
                return_attention_mask=True,
            )
            for name, value in inputs.items():
                if torch.is_tensor(value):
                    inputs[name] = value.to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                cfg_scale=cfg_scale,
                tokenizer=self.processor.tokenizer,
                generation_config={"do_sample": False},
                verbose=False,
                all_prefilled_outputs=copy.deepcopy(cached_prompt),
            )
            audio = outputs.speech_outputs[0]
            if audio is None:
                audios.append(torch.zeros((0,), dtype=torch.float32))
            else:
                audios.append(audio.detach().float().cpu().reshape(-1))
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={"model_outputs": audios, "sr": [sample_rate] * len(audios)},
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Non-streaming ZONOS3-Mini Speech adapter."""

import asyncio
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import msgspec
import torch

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import ARTTSAdapter, PreparedRequest, SpeechServingContext
from vllm_omni.model_executor.models.zonos3.ar_config import Zonos3Architecture
from vllm_omni.model_executor.models.zonos3.prompt import Zonos3PromptBuilder, preset_voices, read_voice
from vllm_omni.model_executor.models.zonos3.sampling import NUM_CODEBOOKS, STOP_TOKEN

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

_EXTRA_RANGES = {"repetition_window": (0, 2000), "repetition_codebooks": (-1, NUM_CODEBOOKS), "min_frames": (0, 2000)}
_EXTRA_KEYS = _EXTRA_RANGES.keys() | {"temperature", "top_k", "top_p", "min_p", "repetition_penalty"}
_UNSUPPORTED = {
    "reference_codes": "reference-code prefixes",
    "ref_audio_codes": "reference-code prefixes",
    "steer": "steering",
    "steering": "steering",
    "laci": "LACI",
    "cfg": "CFG",
    "cfg_scale": "CFG",
    "guidance_scale": "CFG",
    "word_timestamps": "word timestamps",
}


@register_tts_adapter
class Zonos3TTSAdapter(ARTTSAdapter):
    name = "zonos3"
    stage_keys = frozenset({"zonos3"})
    max_new_tokens_min = NUM_CODEBOOKS
    max_new_tokens_max = 2000
    reports_length_truncation = True

    def __init__(self, ctx: SpeechServingContext):
        super().__init__(ctx)
        config = ctx.server.model_config
        hf = config.hf_config
        self.architecture = Zonos3Architecture.from_params(hf.zonos3_params)
        self.builder = Zonos3PromptBuilder(self.architecture, config.model, hf.zonos3_lm_subdir, config.revision)
        self.voices = preset_voices(config.model, config.revision)

    def validate_tts_embedding_dim(self, emb_dim: int) -> str | None:
        if emb_dim != self.architecture.speaker_embedding_dim:
            return "ZONOS3-Mini speaker_embedding must contain 192 finite values"
        return None

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        if not request.input.strip():
            return "Input text cannot be empty"
        if request.ref_audio is not None or request.ref_audio_2 is not None:
            return "ref_audio voice cloning is not supported by ZONOS3-Mini in vLLM-Omni"
        if request.ref_audio_codes is not None or request.ref_text is not None:
            return "Reference-code prefixes are not supported by ZONOS3-Mini in vLLM-Omni"
        if request.word_timestamps:
            return "Word timestamps are not supported by ZONOS3-Mini in vLLM-Omni"
        if request.is_streaming():
            return "Streaming speech is not supported by ZONOS3-Mini in vLLM-Omni"
        if request.instructions is not None or request.task_type not in (None, "Base"):
            return "Instructions and voice design are not supported by ZONOS3-Mini in vLLM-Omni"
        if request.voice and request.speaker_embedding is not None:
            return "Choose one ZONOS3-Mini conditioning input: voice or speaker_embedding"
        if request.voice and request.voice.casefold() not in self.voices:
            return f"Unknown ZONOS3-Mini preset voice: {request.voice}"
        if request.speaker_embedding is not None:
            try:
                speaker = self._speaker(request)
            except (TypeError, ValueError, RuntimeError):
                return self.validate_tts_embedding_dim(0)
            if speaker is None or speaker.shape != (192,) or not speaker.isfinite().all().item():
                return self.validate_tts_embedding_dim(0)
        extra = request.extra_params or {}
        for key in extra:
            if key.casefold() in _UNSUPPORTED:
                return f"{_UNSUPPORTED[key.casefold()]} is not supported by ZONOS3-Mini in vLLM-Omni"
        if unknown := extra.keys() - _EXTRA_KEYS:
            return f"Unsupported ZONOS3-Mini extra_params: {sorted(unknown)}"
        for key, (low, high) in _EXTRA_RANGES.items():
            if key in extra and (type(extra[key]) is not int or not low <= extra[key] <= high):
                return f"ZONOS3-Mini {key} must be an integer in {low}..{high}"
        min_p = extra.get("min_p", 0)
        if (
            isinstance(min_p, bool)
            or not isinstance(min_p, (int, float))
            or not math.isfinite(min_p)
            or not 0 <= min_p <= 1
        ):
            return "ZONOS3-Mini min_p must be a finite number in 0..1"
        try:
            self.builder.canonical_language(request.language)
        except ValueError as error:
            return str(error)
        return self._validate_max_new_tokens(request)

    def _speaker(self, request: "OpenAICreateSpeechRequest") -> torch.Tensor | None:
        if request.speaker_embedding is not None:
            return torch.tensor(request.speaker_embedding, dtype=torch.float32).squeeze(0)
        if request.voice:
            return read_voice(self.voices[request.voice.casefold()])
        return None

    def _build_prompt(self, request: "OpenAICreateSpeechRequest") -> dict:
        return self.builder.build(request.input, language=request.language, speaker_embedding=self._speaker(request))

    async def build(
        self, request: "OpenAICreateSpeechRequest", sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        return PreparedRequest(prompt=await asyncio.to_thread(self._build_prompt, request), model_type=self.name)

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: "OpenAICreateSpeechRequest",
        prompt: dict | None = None,
        request_id: str | None = None,
    ) -> list:
        if prompt is None:
            raise ValueError("ZONOS3-Mini requires a row-counted prompt")
        left = self.ctx.server.model_config.max_model_len - len(prompt["prompt_token_ids"])
        stage0, *rest = sampling_params_list
        max_tokens = min(request.max_new_tokens or stage0.max_tokens or self.max_new_tokens_max, left)
        if max_tokens < self.max_new_tokens_min:
            raise ValueError(f"ZONOS3-Mini effective max_new_tokens must be at least {self.max_new_tokens_min}")
        extra = request.extra_params or {}
        stage0 = msgspec.structs.replace(
            stage0,
            detokenize=False,
            stop_token_ids=[STOP_TOKEN],
            min_p=extra.get("min_p", stage0.min_p),
            max_tokens=max_tokens,
            extra_args={
                **(stage0.extra_args or {}),
                **{key: extra[key] for key in _EXTRA_RANGES if key in extra},
            },
        )
        return [stage0, *rest]

    def collect_response_metadata(self, audio_output: Mapping[str, Any], collect: dict) -> None:
        audio = audio_output.get("audio", audio_output.get("model_outputs"))
        if audio is not None:
            chunks = audio if isinstance(audio, (list, tuple)) else [audio]
            if not any(chunk.numel() for chunk in chunks):
                collect["audio_synthesis_error"] = True

    def _load_supported_speakers(self) -> list[str]:
        return list(self.voices)

    def _load_supported_languages(self) -> frozenset[str]:
        return frozenset(self.builder.languages)

    def _load_codec_frame_rate(self) -> float:
        return 15.0

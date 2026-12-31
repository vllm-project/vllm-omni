# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VibeVoice Realtime cached-voice speech adapter."""

from typing import TYPE_CHECKING, Any

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import (
    ARTTSAdapter,
    OutputPolicy,
    PreparedRequest,
    apply_max_new_tokens,
)

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest


@register_tts_adapter
class VibeVoiceRealtimeAdapter(ARTTSAdapter):
    supports_temperature = False
    stage_keys = frozenset({"vibevoice_realtime"})
    name = "vibevoice_realtime"
    model_archs = frozenset({"VibeVoiceStreamingForConditionalGenerationInference"})

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"
        if request.stream:
            return "VibeVoice realtime currently supports non-streaming speech requests only"
        if request.ref_audio is not None:
            return "VibeVoice realtime currently supports cached voice presets through 'voice', not ref_audio"
        return self._validate_max_new_tokens(request)

    async def build(
        self,
        request: "OpenAICreateSpeechRequest",
        sampling_params_list: list,
        has_inline_ref_audio: bool,
    ) -> PreparedRequest:
        voice = request.voice or "en-Carter_man"
        additional_information: dict[str, Any] = {
            "text": [request.input],
            "voice": voice,
        }
        if request.max_new_tokens is not None:
            additional_information["max_new_tokens"] = int(request.max_new_tokens)
        return PreparedRequest(
            prompt={
                "prompt_token_ids": [1] * max(64, len(request.input) // 2 + 64),
                "additional_information": additional_information,
            },
            model_type="vibevoice_realtime",
            output_policy=OutputPolicy(accumulate_nonstreaming=True),
        )

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: "OpenAICreateSpeechRequest",
        prompt: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> list:
        return apply_max_new_tokens(sampling_params_list, request)

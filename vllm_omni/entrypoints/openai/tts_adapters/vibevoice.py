# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VibeVoice serving adapter for ``/v1/audio/speech``.

Renders the native single-speaker prompt (``render_vibevoice_prompt``) — the
raw request text alone leaves the model without its structured template and
it never emits the audio EOS. Plain requests use the no-voice prompt; a
reference waveform (voice cloning) is passed through as multimodal data with
the placeholder expanded by the processor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import (
    ARTTSAdapter,
    OutputPolicy,
    PreparedRequest,
    apply_max_new_tokens,
    conditioning_cache_salt,
)

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

_DEFAULT_VOICE = "default"

_UNSUPPORTED_OPTIONAL_FIELDS: tuple[tuple[str, str], ...] = (
    ("ref_audio_2", "ref_audio_2"),
    ("speaker_embedding", "speaker_embedding"),
    ("x_vector_only_mode", "x_vector_only_mode"),
    ("task_type", "task_type"),
    ("non_streaming_mode", "non_streaming_mode"),
    ("language", "language"),
    ("ambient_sound", "ambient_sound"),
    ("duration_seconds", "duration_seconds"),
)


@register_tts_adapter
class VibeVoiceAdapter(ARTTSAdapter):
    name = "vibevoice"
    # The pipeline pins temperature=0 via sampling constraints.
    supports_temperature = False
    stage_keys = frozenset({"vibevoice"})
    model_archs = frozenset({"VibeVoiceForConditionalGeneration"})

    def _load_supported_speakers(self) -> list[str]:
        return [_DEFAULT_VOICE]

    def validate(self, request: OpenAICreateSpeechRequest) -> str | None:
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"

        if request.voice is not None and request.voice.lower() != _DEFAULT_VOICE:
            return (
                f"Invalid voice '{request.voice}'. Supported: {_DEFAULT_VOICE}. "
                "Clone a voice by passing ref_audio instead."
            )

        if request.speed is not None and request.speed != 1.0:
            return "VibeVoice does not support 'speed' adjustments"

        if request.instructions is not None:
            return "VibeVoice does not support 'instructions'"

        if request.word_timestamps:
            return "VibeVoice does not support 'word_timestamps'"

        for attr, field in _UNSUPPORTED_OPTIONAL_FIELDS:
            if getattr(request, attr, None) is not None:
                return f"VibeVoice does not support '{field}'"

        return None

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: OpenAICreateSpeechRequest,
        prompt: dict | None = None,
        request_id: str | None = None,
    ) -> list:
        return apply_max_new_tokens(sampling_params_list, request)

    async def build(
        self,
        request: OpenAICreateSpeechRequest,
        sampling_params_list: list,
        has_inline_ref_audio: bool,
    ) -> PreparedRequest:
        from vllm_omni.model_executor.models.vibevoice.prompt import render_vibevoice_prompt

        tts_params: dict = {}
        prompt: dict[str, Any] = {
            "prompt": render_vibevoice_prompt(request.input, reference=has_inline_ref_audio),
        }
        if has_inline_ref_audio and request.ref_audio is not None:
            prompt["multi_modal_data"] = {"audio": request.ref_audio}
        prompt["cache_salt"] = conditioning_cache_salt(request, tts_params)
        return PreparedRequest(
            prompt=prompt,
            tts_params=tts_params,
            model_type=self.name,
            output_policy=OutputPolicy(accumulate_nonstreaming=True),
        )

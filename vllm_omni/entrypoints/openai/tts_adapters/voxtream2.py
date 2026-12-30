# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import (
    ARTTSAdapter,
    OutputPolicy,
    PreparedRequest,
    apply_max_new_tokens,
    conditioning_cache_salt,
)
from vllm_omni.model_executor.models.voxtream2.voxtream2_utils import (
    build_voxtream2_prompt,
    prepare_voxtream2_ref_audio_path,
)

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest


@register_tts_adapter
class Voxtream2Adapter(ARTTSAdapter):
    name = "voxtream2"
    stage_keys = frozenset({"voxtream2"})
    model_archs = frozenset({"Voxtream2ForConditionalGeneration"})
    native_speed_control = True

    def _load_supported_speakers(self) -> list[str]:
        return []

    def _load_supported_languages(self) -> frozenset[str]:
        return frozenset({"English", "en", "Auto"})

    def validate(self, request: OpenAICreateSpeechRequest) -> str | None:
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"
        ref_audio = request.ref_audio
        if ref_audio is None:
            return "Voxtream2 requires 'ref_audio' (reference audio for voice cloning)"
        if isinstance(ref_audio, list):
            if len(ref_audio) != 1:
                return "Voxtream2 accepts exactly one reference audio"
            ref_audio = ref_audio[0]
        format_error = self.ctx.server._validate_ref_audio_format(ref_audio)
        if format_error is not None:
            return format_error
        if request.stream:
            return "Voxtream2 online serving currently supports non-streaming speech requests only"
        return self._validate_max_new_tokens(request)

    def apply_sampling_overrides(self, sampling_params_list, request, prompt=None, request_id=None):
        return apply_max_new_tokens(sampling_params_list, request)

    async def build(
        self,
        request: OpenAICreateSpeechRequest,
        sampling_params_list: list,
        has_inline_ref_audio: bool,
    ) -> PreparedRequest:
        async def resolve_ref_audio(ref_audio: str):
            waveform, sample_rate, _ = await self.ctx.server._resolve_ref_audio(ref_audio)
            return waveform, sample_rate

        ref_audio = request.ref_audio
        if ref_audio is None:
            raise ValueError("Voxtream2 requires 'ref_audio'")
        if isinstance(ref_audio, list):
            ref_audio = ref_audio[0]
        ref_audio_path, temporary_path = await prepare_voxtream2_ref_audio_path(
            ref_audio,
            resolve_ref_audio=resolve_ref_audio,
            uploaded_speakers_dir=self.ctx.server.uploaded_speakers_dir,
            allowed_local_media_path=self.ctx.server._allowed_local_media_path,
        )
        prompt = build_voxtream2_prompt(request.input, ref_audio_path)
        additional_information = prompt["additional_information"]
        if request.speed is not None:
            additional_information["spk_rate"] = float(request.speed)
        prompt["cache_salt"] = conditioning_cache_salt(request)
        return PreparedRequest(
            prompt=prompt,
            tts_params={"_voxtream2_temp_ref_audio_path": temporary_path},
            model_type="voxtream2",
            output_policy=OutputPolicy(accumulate_nonstreaming=True),
        )

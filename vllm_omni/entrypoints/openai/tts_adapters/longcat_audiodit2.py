# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import TYPE_CHECKING

import numpy as np

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import DiffusionTTSAdapter, PreparedRequest

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest


@register_tts_adapter
class LongCatAudioDiT2Adapter(DiffusionTTSAdapter):
    name = "longcat_audiodit2"
    model_archs = frozenset({"LongCatAudioDiT"})
    supports_temperature = False
    supported_output_sample_rates = frozenset({24000})

    def normalize(self, request: "OpenAICreateSpeechRequest") -> None:
        request.voice = self.ctx.server._get_normalized_voice(request.voice)

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"
        if (request.voice or "").strip().lower() not in ("", "default"):
            return "Use voice='default' or supply reference audio and its transcript"
        if bool(request.ref_audio) != bool((request.ref_text or "").strip()):
            return "Provide both ref_audio and ref_text for voice cloning"
        if request.ref_audio:
            return self.ctx.server._validate_ref_audio_format(request.ref_audio)
        return None

    async def build(
        self, request: "OpenAICreateSpeechRequest", sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        prompt: dict[str, object] = {"input": request.input}
        if request.ref_audio:
            samples, sample_rate, _ = await self.ctx.server._resolve_ref_audio_array(request.ref_audio)
            prompt["ref_audio"] = (np.ascontiguousarray(samples, dtype=np.float32), sample_rate)
            prompt["ref_text"] = request.ref_text
        return PreparedRequest(prompt=prompt, tts_params={}, model_type=self.name)
